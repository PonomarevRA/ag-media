"""Выбор кадров и изменившихся областей для одного потока детерминированной модели."""
from dataclasses import dataclass

import numpy as np


Region = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class Decision:
    """Доля изменённых пикселей до расширения. Области задаются как [x1, x2) × [y1, y2)."""

    run: bool
    fraction: float
    regions: tuple[Region, ...]
    reason: str


def _spatial_view(frame: np.ndarray, axes: tuple[int, int]) -> np.ndarray:
    """Размещаем высоту и ширину первыми, сохраняя пакет и каналы для сравнения."""
    if not isinstance(frame, np.ndarray) or np.ma.isMaskedArray(frame):
        raise TypeError("Expected a dense NumPy array")
    if frame.dtype.kind not in "buifc" or frame.dtype.metadata is not None:
        raise TypeError("Expected a numeric tensor without dtype metadata")
    if not frame.size or any(axis < -frame.ndim or axis >= frame.ndim for axis in axes):
        raise ValueError("Expected nonempty spatial dimensions")
    if axes[0] % frame.ndim == axes[1] % frame.ndim:
        raise ValueError("Height and width must be distinct")
    return np.moveaxis(np.asarray(frame), axes, (0, 1))


def _pixel_mask(previous: np.ndarray, current: np.ndarray) -> np.ndarray | None:
    """Сравниваем биты всех каналов, включая знак нуля. Для повтора можно вернуть None."""
    size = current.itemsize
    bits = np.dtype(f"u{size}" if size in (1, 2, 4, 8) else f"V{size}")
    before, after = previous.view(bits), current.view(bits)
    if current.ndim == 2:
        return before != after
    # На статичных кадрах одно плотное сравнение дешевле обхода всех плоскостей.
    if np.array_equal(before, after):
        return None
    # Для обычных RGB и RGBA не создаём разом полную многоканальную маску.
    if current.ndim == 3 and current.shape[2] <= 4:
        mask = before[:, :, 0] != after[:, :, 0]
        for channel in range(1, current.shape[2]):
            mask |= before[:, :, channel] != after[:, :, channel]
        return mask
    return np.any(before != after, axis=tuple(range(2, current.ndim)))


def _regions(mask: np.ndarray, tile: int, halo: int) -> tuple[Region, ...]:
    """Выбираем непустые тайлы в порядке строк. Контекст соседних тайлов может пересекаться."""
    height, width = mask.shape
    rows = np.logical_or.reduceat(mask, np.arange(0, height, tile), axis=0)
    grid = np.logical_or.reduceat(rows, np.arange(0, width, tile), axis=1)
    result = []
    for row, column in zip(*np.nonzero(grid)):
        x, y = int(column) * tile, int(row) * tile
        result.append((max(0, x - halo), max(0, y - halo),
                       min(width, x + tile + halo), min(height, y + tile + halo)))
    return tuple(result)


class Cadence:
    """Один экземпляр на упорядоченный поток с неизменными весами и настройками.

    Нулевой max_fraction разрешает пропуск только при побитовом совпадении.
    Положительный порог даёт приблизительный результат. max_gap ограничивает
    расстояние между запусками в кадрах. По умолчанию ожидаются HW и HWC.
    Для NCHW задайте axes=(-2, -1). Области описывают изменения входа.
    Применимость частичного пересчёта и достаточный halo определяет вызывающий код.
    """

    def __init__(self, max_gap: int, tile: int = 32, max_fraction: float = 0.0, *,
                 axes: tuple[int, int] = (0, 1), halo: int = 0, scene_cut: float = 0.6):
        """Размер тайла и отступ заданы в пикселях. Смена сцены приоритетнее пропуска."""
        for name, value, minimum in (("max_gap", max_gap, 1), ("tile", tile, 1), ("halo", halo, 0)):
            if type(value) is not int or not minimum <= value <= np.iinfo(np.intp).max:
                raise ValueError(f"Invalid {name}")
        if type(max_fraction) not in (int, float) or not 0 <= max_fraction < 1:
            raise ValueError("max_fraction must be in [0, 1)")
        if type(scene_cut) not in (int, float) or not 0 < scene_cut <= 1:
            raise ValueError("scene_cut must be in (0, 1]")
        if not isinstance(axes, tuple) or len(axes) != 2 or any(type(a) is not int for a in axes):
            raise ValueError("Expected (height_axis, width_axis)")
        self.max_gap = max_gap
        self.tile = tile
        self.max_fraction = max_fraction
        self.axes = axes
        self.halo = halo
        self.scene_cut = scene_cut
        self.reset()

    def reset(self) -> None:
        """Забываем кадр при смене потока, модели или после неудачного запуска."""
        self._last: np.ndarray | None = None
        self._skips = 0

    def decide(self, frame: np.ndarray, *, force: bool = False) -> Decision:
        """Сравниваем с последним запуском и сохраняем независимую копию только при run.

        Если запуск отменён или завершился ошибкой, вызовите reset() до следующего кадра.
        При отсутствии сравнимого кадра возвращается fraction=1.
        """
        current = _spatial_view(frame, self.axes)
        previous = self._last
        height, width = current.shape[:2]
        regions = ((0, 0, width, height),)
        fraction = 1.0
        if previous is None:
            reason = "initial"
        elif current.shape != previous.shape or current.dtype != previous.dtype:
            reason = "layout"
        else:
            mask = _pixel_mask(previous, current)
            fraction = 0.0 if mask is None else int(np.count_nonzero(mask)) / mask.size
            if force:
                reason = "forced"
            elif self._skips + 1 >= self.max_gap:
                reason = "refresh"
            elif fraction >= self.scene_cut:
                reason = "scene_cut"
            else:
                regions = _regions(mask, self.tile, self.halo) if mask is not None and fraction else ()
                if fraction <= self.max_fraction:
                    self._skips += 1
                    reason = "below_threshold" if fraction else "unchanged"
                    return Decision(False, fraction, regions, reason)
                reason = "changed"
        if fraction:
            self._last = current.copy(order="K")
        self._skips = 0
        return Decision(True, fraction, regions, reason)
