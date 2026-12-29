"""Локальный кеш результатов чистых операций. NumPy нужен лишь этому модулю SDK."""
from collections import OrderedDict
from hashlib import sha256
from struct import pack
from threading import Lock

import numpy as np


Tensors = np.ndarray | tuple[np.ndarray, ...]
Key = bytes | str | int | tuple
_MAX_ENTRIES = 4096
_MAX_OUTPUTS = 64


def _validate(array: np.ndarray) -> None:
    """Принимаем обычные числовые массивы без ссылок на объекты и скрытых метаданных."""
    if type(array) not in (np.ndarray, np.memmap):
        raise TypeError("Expected a NumPy ndarray or memmap")
    if array.dtype.kind not in "buifc" or array.dtype.metadata is not None:
        raise TypeError("Expected a plain boolean or numeric tensor")


def tensor_key(*arrays: np.ndarray) -> bytes:
    """SHA-256 формы, типа и точных байтов тензоров в порядке C, независимо от шагов.

    Вызывающий код фиксирует входы на время вычисления и добавляет к ключу версию
    модели, операцию и параметры, которые могут повлиять на результат.
    """
    if not arrays:
        raise ValueError("Expected at least one input")
    digest = sha256()
    for array in arrays:
        _validate(array)
        dtype = array.dtype.str.encode("ascii")
        digest.update(pack("!BB", len(dtype), array.ndim))
        digest.update(dtype)
        digest.update(pack(f"!{array.ndim}Q", *array.shape))
        if array.flags.c_contiguous:
            digest.update(array)
        else:
            # Срезы и транспонированные входы обходим блоками без полной копии.
            blocks = np.nditer(array, flags=["buffered", "external_loop"], order="C", buffersize=8192)
            for block in blocks:
                digest.update(block.tobytes())
    return digest.digest()


def _check_key(key: Key) -> None:
    """Ограничиваем метаданные ключа, в том числе вложенных кортежей."""
    pending = [key]
    remaining = 4096
    while pending:
        part = pending.pop()
        remaining -= 64
        if type(part) is tuple:
            if len(part) > 64:
                raise ValueError("Too many key parts")
            pending.extend(part)
        elif type(part) in (bytes, str):
            remaining -= len(part) * (4 if type(part) is str else 1)
        elif type(part) is int:
            remaining -= part.bit_length() // 8
        else:
            raise TypeError("Use bytes, str, int or tuples of these as cache keys")
        if remaining < 0:
            raise ValueError("Oversize cache key")


def _copy(value: Tensors) -> Tensors:
    """Копируем даже срезы и memmap, чтобы не удерживать исходный буфер."""
    if type(value) is tuple:
        return tuple(np.array(item, copy=True, order="C") for item in value)
    return np.array(value, copy=True, order="C")


class TensorStore:
    """Потокобезопасный LRU одного контекста выполнения.

    Лимит в байтах относится к хранимым данным тензоров. Служебные объекты
    ограничены отдельно. Входы и возвращённые копии принадлежат вызывающему коду.
    """

    def __init__(self, max_bytes: int):
        """Нулевой бюджет выключает хранение результатов."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        self._limit = max_bytes
        self._lock = Lock()
        self._items: OrderedDict[Key, tuple[int, Tensors]] = OrderedDict()
        self._bytes = self._hits = self._misses = 0
        self._stores = self._evictions = self._rejected = 0

    def get(self, key: Key) -> Tensors | None:
        """Возвращает независимую изменяемую копию либо None при промахе."""
        _check_key(key)
        with self._lock:
            found = self._items.get(key)
            if found is None:
                self._misses += 1
                return None
            self._hits += 1
            self._items.move_to_end(key)
            return _copy(found[1])

    def put(self, key: Key, value: Tensors) -> bool:
        """Сохраняет снимок. Пустой или слишком большой результат оставляет кеш прежним."""
        _check_key(key)
        outputs = value if type(value) is tuple else (value,)
        size = 0
        if len(outputs) <= _MAX_OUTPUTS:
            for item in outputs:
                _validate(item)
                size += item.nbytes
        with self._lock:
            if not 0 < size <= self._limit:
                self._rejected += 1
                return False
            previous = self._items.pop(key, None)
            if previous is not None:
                self._bytes -= previous[0]
                del previous
            # Освобождаем место до копирования, в том числе при замене значения.
            while self._bytes + size > self._limit or len(self._items) >= _MAX_ENTRIES:
                self._bytes -= self._items.popitem(last=False)[1][0]
                self._evictions += 1
            self._items[key] = (size, _copy(value))
            self._bytes += size
            self._stores += 1
            return True

    def discard_prefix(self, prefix: tuple) -> None:
        """Free results owned by one disabled stage, preserving other branches."""
        if type(prefix) is not tuple or not prefix:
            raise ValueError("Expected a nonempty key prefix")
        _check_key(prefix)
        with self._lock:
            for key in list(self._items):
                if type(key) is tuple and key[:len(prefix)] == prefix:
                    self._bytes -= self._items.pop(key)[0]

    def clear(self) -> None:
        """Освобождает результаты и сохраняет статистику за весь срок работы."""
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def stats(self) -> dict[str, int]:
        """Снимок счётчиков и бюджета в байтах для отчётов JSON."""
        with self._lock:
            return dict(entries=len(self._items), bytes=self._bytes, max_bytes=self._limit,
                        hits=self._hits, misses=self._misses, stores=self._stores,
                        evictions=self._evictions, rejected=self._rejected)
