"""Локальные для одного запуска рабочие буферы и результаты чистых операций."""
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from math import prod
from threading import Lock

import numpy as np

from .tensor_store import _check_key, _validate


class BufferPool:
    """Выдаёт массивы во временное исключительное пользование в рамках лимита."""

    def __init__(self, max_bytes: int):
        """Учитываем и выданные, и свободные буферы. Нулевой бюджет отключает пул."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Invalid buffer budget")
        self.limit = max_bytes
        self.lock = Lock()
        self.free = []
        self.closed = False
        self.active = self.used = self.peak = 0
        self.created = self.reused = self.bypassed = 0
        self.reuse_by_kind = {}

    @contextmanager
    def lease(self, shape, dtype):
        """Вернуть буфер без инициализации либо None для штатного пути.

        Изменять только данные, сохраняя исходный размер, тип и расположение.
        Не сохранять ссылки на массив и его срезы за пределами блока with.
        """
        shape = tuple(shape)
        dtype = np.dtype(dtype)
        if (dtype.kind not in "buifc" or dtype.metadata is not None or len(shape) > 32
                or any(type(dim) is not int or dim <= 0 for dim in shape)):
            raise ValueError("Expected positive dimensions and numeric dtype")
        with self.lock:
            array = self._take(shape, dtype)
            if array is None:
                self.bypassed += 1
            else:
                self.active += 1
                reserved = array.nbytes
        try:
            yield array
        finally:
            if array is not None:
                with self.lock:
                    self.active -= 1
                    # Клиент мог изменить даже размер массива. В учёте остаётся
                    # исходный резерв, а несовместимый буфер нельзя выдавать повторно.
                    flags = array.flags
                    reusable = (flags.writeable and flags.owndata and flags.c_contiguous
                                and flags.aligned and array.shape == shape and array.dtype == dtype
                                and array.dtype.metadata is None and array.nbytes == reserved)
                    if self.closed or not reusable:
                        self.used -= reserved
                    else:
                        self.free.append(array)

    def _take(self, shape, dtype):
        """Под блокировкой выбираем точное совпадение, вытесняем только свободные."""
        size = prod(shape) * dtype.itemsize
        if self.closed or size > self.limit or self.active >= 64:
            return None
        for index, array in enumerate(self.free):
            if array.shape == shape and array.dtype == dtype:
                self.reused += 1
                self.reuse_by_kind[dtype.kind] = self.reuse_by_kind.get(dtype.kind, 0) + 1
                return self.free.pop(index)
        while self.free and (size + self.used > self.limit or self.active + len(self.free) >= 64):
            self.used -= self.free.pop(0).nbytes
        if size + self.used > self.limit:
            return None
        try:
            array = np.empty(shape, dtype=dtype)
        except MemoryError:
            return None
        self.created += 1
        self.used += size
        self.peak = max(self.peak, self.used)
        return array

    def close(self):
        """Отдать свободную память сразу, активные массивы после завершения их операций."""
        with self.lock:
            self.closed = True
            self.used -= sum(item.nbytes for item in self.free)
            self.free.clear()


class SharedTransforms:
    """Объединяет запросы по ключу источника, операции и всех её параметров."""

    def __init__(self, max_bytes: int):
        """Лимит касается удерживаемых результатов, исключая данные активных клиентов."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Invalid transform budget")
        self.limit = max_bytes
        self.lock = Lock()
        self.ready = OrderedDict()
        self.pending = {}
        self.used = self.peak = 0
        self.hits = self.joined = self.computed = 0
        self.closed = False

    def run(self, key, compute):
        """Вычислить собственный числовой массив и передать только для чтения.

        Ключ однозначно идентифицирует неизменные входы. Функция не должна
        обращаться к этому же ключу или возвращать рабочий буфер.
        """
        _check_key(key)
        with self.lock:
            if key in self.ready:
                self.hits += 1
                self.ready.move_to_end(key)
                return self.ready[key]
            future = self.pending.get(key)
            owner = future is None
            if not owner:
                self.joined += 1
            elif not self.closed and self.limit and len(self.pending) < 64:
                self.computed += 1
                self.pending[key] = future = Future()
        if not owner:
            return future.result()
        try:
            result = compute()
            _validate(result)
            if not result.flags.owndata:
                result = result.copy()
            result.setflags(write=False)
            if future is not None:
                self._retain(key, result)
                future.set_result(result)
            return result
        except BaseException as error:
            if future is not None:
                future.set_exception(error)
            raise
        finally:
            if future is not None:
                with self.lock:
                    del self.pending[key]

    def _retain(self, key, result):
        """Удаление из кеша оставляет выданные ссылки действительными."""
        with self.lock:
            if self.closed or not 0 < result.nbytes <= self.limit:
                return
            while self.used + result.nbytes > self.limit or len(self.ready) >= 128:
                self.used -= self.ready.popitem(last=False)[1].nbytes
            self.ready[key] = result
            self.used += result.nbytes
            self.peak = max(self.peak, self.used)

    def close(self):
        """Запретить повторное заполнение кеша поздними вычислениями."""
        with self.lock:
            self.closed = True
            self.ready.clear()
            self.used = 0
