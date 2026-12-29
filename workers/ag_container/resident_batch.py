"""Пакетный сервер AGC1 для одного исполнителя с несколькими клиентами."""
import asyncio
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import TypeVar

from .resident import MAX_BYTES, _HELLO, _LENGTH, _duration, _listener

Session = TypeVar("Session")


class _Group:
    """Собирает совместимые запросы до заполнения пакета или истечения окна."""

    def __init__(self, handler, capacity, window, executor=None):
        """Сохранить обработчик и пределы для одного цикла событий."""
        self.handler = handler
        self.executor = executor
        self.capacity = capacity
        self.window = window
        self.pending = []
        self.used = 0
        self.timer = None
        self.clients = 0

    def enqueue(self, session, payload, cost):
        """Вернуть ожидание отдельного ответа, не задерживая одиночного клиента."""
        if type(cost) is not int or not 0 <= cost <= self.capacity:
            raise ValueError("Invalid request cost")
        if self.pending and (not cost or self.used + cost > self.capacity):
            self.flush()
        loop = asyncio.get_running_loop()
        reply = loop.create_future()
        self.pending.append((session, payload, reply))
        self.used += cost
        if not cost or self.used == self.capacity or len(self.pending) == self.clients:
            self.flush()
        elif self.timer is None:
            self.timer = loop.call_later(self.window, self.flush)
        return reply

    @staticmethod
    def _deliver(future, answer):
        """Завершать ожидание только в потоке цикла событий."""
        if not future.done():
            future.set_result(answer)

    def _stream(self, loop, group):
        """Отдавать готовые результаты независимо от более длинных записей пакета."""
        requests = [(state, data) for state, data, _ in group]
        index = 0
        try:
            for answer in self.handler(requests):
                if index >= len(group):
                    raise ValueError("Too many resident responses")
                loop.call_soon_threadsafe(self._deliver, group[index][2], answer)
                index += 1
            if index != len(group):
                raise ValueError("Missing resident responses")
        except Exception as exc:
            loop.call_soon_threadsafe(loop.call_exception_handler,
                                      {"message": "Resident stream failed", "exception": exc})
        finally:
            # Уже отправленные результаты не повторяются после сбоя генератора.
            for _, _, future in group[index:]:
                loop.call_soon_threadsafe(self._deliver, future, None)

    def flush(self):
        """Вызвать обработчик последовательно и отправить каждому только его ответ."""
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        group, self.pending = self.pending, []
        self.used = 0
        if self.executor is not None:
            self.executor.submit(self._stream, asyncio.get_running_loop(), group)
            return
        try:
            answers = self.handler([(state, data) for state, data, _ in group])
            if not isinstance(answers, list) or len(answers) != len(group):
                raise ValueError("Invalid number of responses")
        except Exception as error:
            # Повторять пакет нельзя, поскольку состояние модели могло измениться.
            asyncio.get_running_loop().call_exception_handler(
                {"message": "Resident batch failed", "exception": error})
            answers = [None] * len(group)
        for (_, _, future), answer in zip(group, answers):
            if not future.cancelled():
                future.set_result(answer)


async def _exchange(reader, writer, session, group, cost, idle, limit, immediate):
    """Оставлять у каждого клиента максимум один запрос в очереди."""
    writer.write(_HELLO)
    while True:
        async with asyncio.timeout(idle):
            await writer.drain()
            size, = _LENGTH.unpack(await reader.readexactly(_LENGTH.size))
            if not 1 <= size <= limit:
                return
            data = await reader.readexactly(size)
        # A status read must not have to wait behind the work it is observing.
        reply = immediate(session, data) if immediate is not None else None
        if reply is None:
            reply = await group.enqueue(session, data, cost(session, data))
        if type(reply) is not bytes or not 1 <= len(reply) <= MAX_BYTES:
            return
        writer.write(_LENGTH.pack(len(reply)))
        writer.write(reply)
        del data, reply


async def _run(listener, group, new_session, cost, idle, clients, limit, immediate):
    """Отклонять лишние подключения и считать простой после ухода последнего."""
    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    expiry = loop.call_later(idle, stopped.set)

    async def accept(reader, writer):
        """Сбой отдельного канала не завершает сервер и не сбрасывает чужие сеансы."""
        nonlocal expiry
        if group.clients >= clients or stopped.is_set():
            writer.close()
            return
        expiry.cancel()
        group.clients += 1
        try:
            await _exchange(reader, writer, new_session(), group, cost, idle, limit, immediate)
        except (OSError, asyncio.IncompleteReadError, ValueError):
            pass
        finally:
            writer.transport.abort()
            group.clients -= 1
            if group.clients == 0:
                expiry = loop.call_later(idle, stopped.set)

    async with await asyncio.start_unix_server(accept, sock=listener, backlog=clients):
        await stopped.wait()


def serve_batched(directory: Path,
                  handler: Callable[[list[tuple[Session, bytes]]], Iterable[bytes | None]],
                  *, new_session: Callable[[], Session],
                  cost: Callable[[Session, bytes], int], capacity: int,
                  max_clients: int = 8, max_bytes: int = MAX_BYTES,
                  window_seconds: float = .001, idle_seconds: float = 90.,
                  stream_replies: bool = False,
                  immediate: Callable[[Session, bytes], bytes | None] | None = None) -> None:
    """Собрать запросы разных соединений AGC1 в одном потоке исполнения.

    При stream_replies=True обработчик возвращает итератор на отдельном
    потоке. Каждый yield завершает соответствующий запрос, поэтому нельзя
    менять его состояние после выдачи ответа. Следующий пакет ждёт свой ход.

    immediate вызывается в потоке цикла событий до cost. Он может вернуть
    готовый ответ для быстрой проверки состояния или None для постановки
    запроса в очередь. Не запускайте в нём вычисления или блокирующий ввод.

    new_session создаёт состояние соединения. cost возвращает число позиций
    от 1 до capacity либо 0 для немедленного одиночного вызова. Для каждого
    входа верните bytes в том же порядке либо None для разрыва его соединения.
    При исключении обработчика разрываются соединения этого пакета. Окно
    ожидания идёт от первого запроса. Верхняя граница числа запросов в памяти
    равна max_clients, размер каждого входа ограничен max_bytes.
    """
    for value, maximum in ((capacity, MAX_BYTES), (max_clients, 64), (max_bytes, MAX_BYTES)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError("Invalid resident batch limit")
    idle = _duration(idle_seconds)
    window = _duration(window_seconds)
    if window >= idle:
        raise ValueError("Batch window must be shorter than idle timeout")
    if immediate is not None and not callable(immediate):
        raise ValueError("Expected an immediate request hook")
    if type(stream_replies) is not bool:
        raise ValueError("Expected boolean stream_replies")
    worker = ThreadPoolExecutor(max_workers=1) if stream_replies else nullcontext()
    with worker as executor, _listener(directory) as listener:
        group = _Group(handler, capacity, window, executor)
        asyncio.run(_run(listener, group, new_session, cost, idle, max_clients, max_bytes, immediate))
