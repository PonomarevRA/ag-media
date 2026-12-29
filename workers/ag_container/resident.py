"""Локальный резидентный обработчик для доверенного пользователя POSIX.

Каталог под доверенным родителем выбирает владелец сервиса. Он один для данной
версии весов, приложения и протокола. Обработчик отвечает за сброс состояния
между задачами. В канал передаются только байты без десериализации объектов.
"""
from collections.abc import Callable
from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
import socket
import stat
from struct import Struct
import subprocess
from threading import Thread
import time

MAX_BYTES = 32 << 20
_LENGTH = Struct("!I")
_HELLO = b"AGC1"


def _duration(value: float) -> float:
    """Проверить секунды до создания файлов и процессов."""
    if type(value) not in (int, float) or not 0 < value <= 86400 or not math.isfinite(value):
        raise ValueError("Expected a positive timeout of at most one day")
    return float(value)


def _left(deadline: float) -> float:
    """Один срок для всего пакета, даже при получении по одному байту."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Resident service deadline expired")
    return remaining


def _endpoint(directory: Path) -> Path:
    """Создать закрытый каталог и отклонить ссылку либо чужой каталог."""
    path = Path(directory).absolute()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Expected a private local directory owned by this user")
    address = path / "gpu.sock"
    if len(os.fsencode(address)) > 103:
        raise ValueError("Unix socket path too long, choose a shorter directory")
    return address


@contextmanager
def _lock(path: Path, deadline: float):
    """Два независимых замка защищают запуск клиента и время жизни слушателя."""
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_nlink != 1):
            raise PermissionError("Unsafe lock file")
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(min(.01, _left(deadline)))
        yield
    finally:
        os.close(fd)


def _inode(path: Path) -> tuple[int, int] | None:
    """Не подключаться к ссылкам и не удалять чужие узлы файловой системы."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
        raise PermissionError("Unsafe socket path")
    return info.st_dev, info.st_ino


def _read(peer: socket.socket, size: int, deadline: float) -> bytes:
    """Прочитать объявленное число байтов или отклонить оборванный пакет."""
    buffer = bytearray(size)
    rest = memoryview(buffer)
    while rest:
        peer.settimeout(_left(deadline))
        count = peer.recv_into(rest)
        if not count:
            raise ConnectionError("Resident peer closed")
        rest = rest[count:]
    return bytes(buffer)


def _receive(peer: socket.socket, deadline: float) -> bytes:
    """Проверить длину до выделения памяти под содержимое."""
    size, = _LENGTH.unpack(_read(peer, _LENGTH.size, deadline))
    if not 1 <= size <= MAX_BYTES:
        raise ConnectionError("Invalid resident frame length")
    return _read(peer, size, deadline)


def _send(peer: socket.socket, payload: bytes, deadline: float) -> None:
    """Отправить заголовок и тело без склеивания больших буферов."""
    if type(payload) is not bytes or not 1 <= len(payload) <= MAX_BYTES:
        raise ValueError("Expected a bytes payload from one byte to 32 MiB")
    peer.settimeout(_left(deadline))
    peer.sendall(_LENGTH.pack(len(payload)))
    peer.settimeout(_left(deadline))
    peer.sendall(payload)


class Client:
    """Последовательное соединение одного клиента. Освободите очередь вызовом close()."""

    def __init__(self, peer: socket.socket, timeout: float):
        """Сохранить принятый канал и предельную длительность одного обмена."""
        self._peer = peer
        self._timeout = timeout

    def request(self, data: bytes, *, timeout: float | None = None) -> bytes:
        """Ограничить один обмен указанным числом секунд. Ошибка ввода-вывода закрывает канал."""
        duration = self._timeout if timeout is None else _duration(timeout)
        deadline = time.monotonic() + duration
        try:
            _send(self._peer, data, deadline)
            return _receive(self._peer, deadline)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Завершить сеанс, оставив сервис доступным для следующего клиента."""
        self._peer.close()


def _connect(path: Path, deadline: float) -> socket.socket | None:
    """Дождаться своей очереди. Подтверждение посылается только после accept."""
    if _inode(path) is None:
        return None
    peer = socket.socket(socket.AF_UNIX)
    try:
        peer.settimeout(_left(deadline))
        try:
            peer.connect(str(path))
        except (FileNotFoundError, ConnectionRefusedError):
            peer.close()
            return None
        if _read(peer, len(_HELLO), deadline) != _HELLO:
            raise ConnectionError("Unexpected resident protocol")
        return peer
    except BaseException:
        peer.close()
        raise


def connect_or_start(directory: Path, command: list[str], *, timeout: float = 30.0) -> Client:
    """Подключиться либо запустить точную команду владельца, включая путь каталога.

    Лимит в секундах действует отдельно на подключение и на каждый обмен.
    Сервер наследует окружение, но не поток событий или терминал клиента.
    """
    timeout = _duration(timeout)
    deadline = time.monotonic() + timeout
    path = _endpoint(directory)
    with _lock(path.with_name("startup.lock"), deadline):
        peer = _connect(path, deadline)
        if peer is not None:
            return Client(peer, timeout)
        return _start(path, command, timeout, deadline)


def _start(path: Path, command: list[str], timeout: float, deadline: float) -> Client:
    """Остановить только собственный процесс, если он не успел открыть канал."""
    _left(deadline)
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
    try:
        while True:
            time.sleep(min(.02, _left(deadline)))
            if child.poll() is not None:
                raise ConnectionError(f"Resident failed to start, exit={child.returncode}")
            peer = _connect(path, deadline)
            if peer is not None:
                # Забрать статус после будущего выхода сервера, если клиент ещё жив.
                Thread(target=child.wait, daemon=True).start()
                return Client(peer, timeout)
    except BaseException:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=.25)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        raise


def _reclaim(path: Path) -> None:
    """Снимать только мёртвый сокет, удерживая замок слушателя."""
    previous = _inode(path)
    if previous is None:
        return
    with socket.socket(socket.AF_UNIX) as probe:
        probe.settimeout(.2)
        try:
            probe.connect(str(path))
        except FileNotFoundError:
            return
        except ConnectionRefusedError:
            if previous == _inode(path):
                path.unlink()
            return
    raise FileExistsError("Resident socket is already in use")


def _session(peer: socket.socket, handler: Callable[[bytes], bytes], idle: float) -> None:
    """Ошибки транспорта завершают сеанс, ошибки вычислений завершают сервис."""
    try:
        peer.settimeout(idle)
        peer.sendall(_HELLO)
    except OSError:
        return
    while True:
        try:
            payload = _receive(peer, time.monotonic() + idle)
        except OSError:
            return
        answer = handler(payload)
        try:
            _send(peer, answer, time.monotonic() + idle)
        except OSError:
            return
        del payload, answer


@contextmanager
def _listener(directory: Path):
    """Удерживать приватный адрес до остановки любого варианта сервера."""
    path = _endpoint(directory)
    with _lock(path.with_name("server.lock"), time.monotonic() + .2):
        _reclaim(path)
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(path))
            bound = _inode(path)
            try:
                listener.listen(8)
                yield listener
            finally:
                if bound is not None and _inode(path) == bound:
                    path.unlink()


def serve(directory: Path, handler: Callable[[bytes], bytes], *, idle_seconds: float = 90.0) -> None:
    """Один исполнитель на все сеансы. Остановка после простоя между клиентами.

    idle_seconds ограничивает также ожидание очередного пакета от клиента.
    Во время вызова обработчика дедлайн ожидания контролирует клиент.
    """
    idle = _duration(idle_seconds)
    with _listener(directory) as listener:
        listener.settimeout(idle)
        while True:
            try:
                peer, _ = listener.accept()
            except TimeoutError:
                return
            with peer:
                _session(peer, handler, idle)
