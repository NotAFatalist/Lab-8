"""Лабораторная работа №8 «Работа с OpenCV», вариант 10 — Задание 2.

Тема задания: отслеживание метки ``ref-point.jpg`` и модификация программы по
варианту 10 (README.md, таблица вариантов):
    «Переворачивайте кадр каждый раз, когда метка попадает в квадрат
    150 на 150 пикселей ровно по центру кадра».

Что реализовано:
    1) поиск метки на кадре двумя способами:
       — основной способ из задания: многомасштабный template matching по
         эталону ``ref-point.jpg`` (метка — круг, разбитый на четыре сектора),
         с дополнительной проверкой рисунка секторов;
       — быстрый геометрический детектор круглой тёмной метки (кольца с более
         светлым центром). Он нужен потому, что в приложенном видео
         ``sample.mp4`` снята не ref-point, а кольцевая метка — см. пояснение и
         измерения в SOLUTION.md. В режиме ``auto`` он проверяется первым,
         а template matching запускается, если кольца в кадре нет;
    2) отрисовка рамки найденной метки, её центра и центрального квадрата
       150x150 px;
    3) правило варианта 10: при входе центра метки в центральный квадрат кадр
       переворачивается. Переворот — поворот на 180° (режим по умолчанию),
       доступны также зеркальные режимы ``hflip``/``vflip``;
    4) режим проверки на видеофайле (``--source sample.mp4``) и режим камеры
       (``--source 0``); запись размеченного видео, монтажа моментов переворота
       и полосы кадров в каталог ``output``;
    5) самопроверка без камеры (``--self-test``): геометрия квадрата, правило
       переворота, оба детектора на синтетических сценах и полный проход
       обработки кадра.

Как запускать::

    python lab8_tracking.py --source sample.mp4
    python lab8_tracking.py --source 0
    python lab8_tracking.py --source sample.mp4 --show
    python lab8_tracking.py --self-test

Результаты по умолчанию складываются в каталог ``output``:
    task2_tracking_<имя_видео>.mp4 — размеченное видео;
    task2_flip_moments.png        — кадры, на которых сработал переворот;
    task2_tracking_strip.png      — несколько кадров обработки подряд.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Константы: магические числа вынесены сюда с пояснениями.
# ---------------------------------------------------------------------------
LAB_NUMBER: int = 8
VARIANT: int = 10

# Правило варианта 10: сторона центрального квадрата ровно по центру кадра.
CENTER_SQUARE_SIDE: int = 150

# ---------------------------------------------------------------------------
# Параметры поиска метки многомасштабным template matching по ref-point.jpg.
# ---------------------------------------------------------------------------
DEFAULT_TEMPLATE_PATH: str = "ref-point.jpg"
# Порог нормированной корреляции TM_CCOEFF_NORMED: 0.62 отсекает «похожие»
# участки, но допускает небольшой смаз/шум реальной камеры.
TEMPLATE_MATCH_THRESHOLD: float = 0.62
# Масштабы эталона: от 0.18 (мелкая метка ~38 px) до 1.0 (эталон целиком).
TEMPLATE_SCALES: tuple[float, ...] = (0.18, 0.24, 0.32, 0.42, 0.56, 0.75, 1.0)
# Сколько локальных максимумов карты корреляции брать с каждого масштаба.
TEMPLATE_PEAKS_PER_SCALE: int = 3
# Сколько лучших кандидатов проверять на рисунок секторов за один кадр.
TEMPLATE_MAX_CANDIDATES: int = 12
# Минимальный перепад средней яркости между «белой» и «чёрной» диагоналями
# метки ref-point (в градациях 0..255): отсекает однотонный фон.
TEMPLATE_MIN_QUADRANT_CONTRAST: float = 25.0
# Минимальная сторона сектора, на которой ещё имеет смысл проверка.
TEMPLATE_MIN_QUADRANT_SIDE: int = 6

# ---------------------------------------------------------------------------
# Параметры геометрического детектора кольцевой метки.
# Значения подобраны под видео 640x480 (sample.mp4), для другого разрешения
# размеры метки в пикселях будут другими.
# ---------------------------------------------------------------------------
RING_BLUR_KERNEL: tuple[int, int] = (5, 5)
RING_ADAPTIVE_BLOCK_SIZE: int = 31
RING_ADAPTIVE_C: int = 10
RING_CLOSE_KERNEL: int = 3
RING_MIN_AREA: float = 200.0      # px^2, метка крупнее шума и мелких деталей
RING_MAX_AREA: float = 3000.0     # px^2, метка мельче крупных тёмных пятен
RING_MIN_SIDE: int = 12           # px, минимальная сторона рамки метки
RING_MAX_SIDE: int = 70           # px, максимальная сторона рамки метки
RING_MIN_ASPECT: float = 0.65     # метка круглая: ширина/высота около 1
RING_MAX_ASPECT: float = 1.5
RING_MIN_CIRCULARITY: float = 0.55  # 4*pi*S/P^2 = 1 для идеального круга
RING_MIN_INNER_CONTRAST: float = 25.0  # центр кольца светлее самого кольца
RING_INNER_RADIUS_DIVISOR: int = 5     # радиус внутренней области = min(w,h)/5
# Максимальный «прыжок» метки между кадрами при поиске ближайшего кандидата.
MAX_TRACK_JUMP_PX: float = 120.0

# ---------------------------------------------------------------------------
# Отрисовка (цвета в порядке BGR, как принято в OpenCV).
# ---------------------------------------------------------------------------
COLOR_MARKER: tuple[int, int, int] = (0, 255, 0)          # зелёный — метка вне квадрата
COLOR_MARKER_INSIDE: tuple[int, int, int] = (0, 165, 255)  # оранжевый — метка в квадрате
COLOR_SQUARE: tuple[int, int, int] = (255, 255, 0)         # голубой — центральный квадрат
COLOR_LOST: tuple[int, int, int] = (0, 0, 255)             # красный — метка не найдена
COLOR_TEXT: tuple[int, int, int] = (255, 255, 255)
COLOR_FLIP: tuple[int, int, int] = (0, 215, 255)           # жёлтый — факт переворота
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE: float = 0.5
FONT_THICKNESS: int = 1
HUD_PADDING: int = 8
HUD_LINE_GAP: int = 4
SQUARE_THICKNESS: int = 2
MARKER_BOX_THICKNESS: int = 2
MARKER_CROSS_SIZE: int = 12
MARKER_DOT_RADIUS: int = 3

# Оформление монтажей.
MONTAGE_PANEL_WIDTH: int = 320
MONTAGE_GAP: int = 6
MONTAGE_CAPTION_HEIGHT: int = 24
MONTAGE_BACKGROUND: tuple[int, int, int] = (24, 24, 24)
MONTAGE_CAPTION_SCALE: float = 0.45
FLIP_MONTAGE_LIMIT: int = 6   # сколько моментов переворота показывать в монтаже
STRIP_FRAME_COUNT: int = 4    # сколько кадров показывать в полосе

# Видео.
DEFAULT_FPS: float = 30.0
VIDEO_FOURCC: str = "mp4v"
WINDOW_NAME: str = "Lab 8 - variant 10 tracking"

# Каталоги по умолчанию считаются от каталога скрипта.
LAB_DIR: Path = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR: Path = Path("output")

# Тип метки, которую рисуем в синтетических кадрах самопроверки.
SYNTHETIC_BACKGROUND: int = 200
SYNTHETIC_MARKER_COLOR: tuple[int, int, int] = (40, 40, 40)
SYNTHETIC_RING_RADIUS: int = 20
SYNTHETIC_RING_THICKNESS: int = 5


class FlipMode(str, Enum):
    """Режим переворота кадра, который применяется по правилу варианта 10."""

    ROT_180 = "rot180"  # поворот на 180° — «перевернуть» кадр (по умолчанию)
    HFLIP = "hflip"     # зеркало по горизонтали
    VFLIP = "vflip"     # зеркало по вертикали


class DetectMethod(str, Enum):
    """Способ поиска метки на кадре."""

    AUTO = "auto"          # сначала шаблон, при неудаче — геометрический детектор
    TEMPLATE = "template"  # только template matching по ref-point.jpg
    RING = "ring"          # только геометрический детектор кольцевой метки


# Человекочитаемые названия режимов для консоли и HUD.
FLIP_MODE_TITLES: dict[FlipMode, str] = {
    FlipMode.ROT_180: "rotate 180",
    FlipMode.HFLIP: "horizontal flip",
    FlipMode.VFLIP: "vertical flip",
}


@dataclass(frozen=True)
class CentralSquare:
    """Центральный квадрат ``side x side`` пикселей ровно по центру кадра."""

    left: int
    top: int
    side: int

    @classmethod
    def for_frame(cls, width: int, height: int, side: int) -> "CentralSquare":
        """Построить квадрат по размеру кадра; для крошечных кадров — ужать."""
        side = min(side, width, height)
        return cls(left=(width - side) // 2, top=(height - side) // 2, side=side)

    @property
    def right(self) -> int:
        """Правая граница квадрата (включается в проверку попадания)."""
        return self.left + self.side

    @property
    def bottom(self) -> int:
        """Нижняя граница квадрата (включается в проверку попадания)."""
        return self.top + self.side

    @property
    def rect(self) -> tuple[int, int, int, int]:
        """Квадрат в формате (x, y, w, h), как у cv2.boundingRect."""
        return self.left, self.top, self.side, self.side

    def contains(self, point: tuple[int, int]) -> bool:
        """Проверить, попала ли точка (например, центр метки) в квадрат.

        Границы квадрата включаются: именно по ним рисуется рамка, а проверка
        остаётся симметричной относительно переворота кадра (иначе точка ровно
        на границе после отражения могла бы «выйти» из квадрата и вызвать
        лишний переворот).
        """
        x, y = point
        return self.left <= x <= self.right and self.top <= y <= self.bottom


@dataclass(frozen=True)
class Marker:
    """Найденная метка: рамка, центр, «уверенность» и способ поиска."""

    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    score: float
    method: str


@dataclass
class FlipState:
    """Состояние правила «переворачивать кадр при попадании метки в центр».

    Переворот выполняется по фронту (когда метка входит в квадрат), а не каждый
    кадр нахождения внутри: иначе кадр «дрожал» бы всё время, пока метка лежит
    в центральном квадрате.
    """

    flipped: bool = False          # текущая ориентация кадра
    flip_count: int = 0            # сколько раз кадр переворачивался
    inside_previous: bool = False  # была ли метка в квадрате на прошлом кадре

    def register(self, inside: bool) -> bool:
        """Учесть факт попадания метки в квадрат; вернуть True при перевороте."""
        flipped_now = False
        if inside and not self.inside_previous:
            # Метка только что вошла в квадрат — переворачиваем кадр.
            self.flipped = not self.flipped
            self.flip_count += 1
            flipped_now = True
        self.inside_previous = inside
        return flipped_now


@dataclass(frozen=True)
class FrameResult:
    """Результат обработки одного кадра — для статистики и отрисовки."""

    index: int
    marker: Marker | None
    inside: bool
    flipped_now: bool
    flipped: bool
    flip_count: int


class TemplateMarkerDetector:
    """Поиск метки ``ref-point.jpg`` многомасштабным template matching."""

    def __init__(
        self,
        template_path: Path,
        threshold: float = TEMPLATE_MATCH_THRESHOLD,
        scales: tuple[float, ...] = TEMPLATE_SCALES,
    ) -> None:
        template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise FileNotFoundError(
                f"Не удалось прочитать эталон метки: {template_path}"
            )
        self._template = template
        self._threshold = threshold
        self._scales = scales
        # Кэш уменьшенных (и при необходимости перевёрнутых) эталонов:
        # ключ — (режим переворота, признак перевёрнутости, масштаб).
        self._cache: dict[tuple[str, bool, float], np.ndarray] = {}

    def _scaled_template(
        self,
        scale: float,
        mode: FlipMode,
        flipped: bool,
    ) -> np.ndarray:
        """Вернуть (и закэшировать) эталон нужного масштаба и ориентации."""
        key = (mode.value, flipped, scale)
        cached = self._cache.get(key)
        if cached is None:
            cached = cv2.resize(
                self._template,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )
            if flipped:
                # Кадр перевёрнут — значит, и метка на нём перевёрнута:
                # эталон для сравнения нужно перевернуть так же.
                cached = apply_flip(cached, mode)
            self._cache[key] = cached
        return cached

    def detect(
        self,
        gray: np.ndarray,
        mode: FlipMode,
        flipped: bool,
    ) -> Marker | None:
        """Найти метку на полутоновом кадре; вернуть None, если уверенности нет.

        Одного максимума корреляции недостаточно: на однотонном фоне
        TM_CCOEFF_NORMED иногда даёт «ложные» пики 0.6-0.8. Поэтому у каждого
        кандидата дополнительно проверяется рисунок метки: два противоположных
        сектора должны быть заметно темнее двух других.
        """
        frame_height, frame_width = gray.shape[:2]
        candidates: list[Marker] = []
        for scale in self._scales:
            template = self._scaled_template(scale, mode, flipped)
            template_height, template_width = template.shape[:2]
            # Эталон не может быть больше кадра — такой масштаб пропускаем.
            if template_height >= frame_height or template_width >= frame_width:
                continue
            correlation = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            for left, top in self._top_peaks(
                correlation,
                count=TEMPLATE_PEAKS_PER_SCALE,
                radius=max(4, min(template_height, template_width) // 2),
            ):
                score = float(correlation[top, left])
                if score < self._threshold:
                    continue
                candidates.append(
                    Marker(
                        center=(
                            left + template_width // 2,
                            top + template_height // 2,
                        ),
                        bbox=(left, top, template_width, template_height),
                        score=score,
                        method="template",
                    )
                )

        # Самые уверенные кандидаты проверяем первыми.
        candidates.sort(key=lambda marker: marker.score, reverse=True)
        for marker in candidates[:TEMPLATE_MAX_CANDIDATES]:
            left, top, width, height = marker.bbox
            patch = gray[top: top + height, left: left + width]
            # Приводим вырезанный фрагмент к исходной ориентации метки,
            # чтобы проверка секторов всегда работала в одном базисе.
            if flipped:
                patch = apply_flip(patch, mode)
            if self._looks_like_ref_point(patch):
                return marker
        return None

    @staticmethod
    def _top_peaks(
        correlation: np.ndarray,
        count: int,
        radius: int,
    ) -> list[tuple[int, int]]:
        """Вернуть до ``count`` локальных максимумов карты корреляции.

        После каждого найденного пика его окрестность «гасится», чтобы
        следующий максимум приходился на другое место кадра.
        """
        peaks: list[tuple[int, int]] = []
        working = correlation.copy()
        for _ in range(count):
            _, max_value, _, max_location = cv2.minMaxLoc(working)
            if max_value <= -1.0:
                break
            left, top = int(max_location[0]), int(max_location[1])
            peaks.append((left, top))
            working[
                max(0, top - radius): top + radius + 1,
                max(0, left - radius): left + radius + 1,
            ] = -1.0
        return peaks

    @staticmethod
    def _looks_like_ref_point(patch: np.ndarray) -> bool:
        """Проверить рисунок метки ref-point: тёмные секторы TL и BR.

        Метка ref-point — круг, разбитый на четыре сектора: левый верхний и
        правый нижний чёрные, два других белые. У кольцевой метки и у
        однотонного фона такого перепада между диагоналями нет, поэтому
        проверка отсекает ложные срабатывания template matching.
        """
        height, width = patch.shape[:2]
        half_height, half_width = height // 2, width // 2
        if (
            half_height < TEMPLATE_MIN_QUADRANT_SIDE
            or half_width < TEMPLATE_MIN_QUADRANT_SIDE
        ):
            return False
        top_left = float(patch[:half_height, :half_width].mean())
        top_right = float(patch[:half_height, half_width:].mean())
        bottom_left = float(patch[half_height:, :half_width].mean())
        bottom_right = float(patch[half_height:, half_width:].mean())
        # Средняя яркость «чёрной» диагонали против «белой» диагонали.
        dark_diagonal = (top_left + bottom_right) / 2.0
        light_diagonal = (top_right + bottom_left) / 2.0
        return light_diagonal - dark_diagonal >= TEMPLATE_MIN_QUADRANT_CONTRAST


class RingMarkerDetector:
    """Геометрический поиск круглой тёмной метки (кольца) на светлом фоне.

    Используется как запасной способ: на видео sample.mp4 снята именно кольцевая
    метка, а не ref-point, поэтому template matching по ref-point там не срабатывает.
    """

    def detect(
        self,
        gray: np.ndarray,
        previous_center: tuple[int, int] | None = None,
    ) -> Marker | None:
        """Найти кольцевую метку; previous_center помогает выбрать кандидата."""
        blurred = cv2.GaussianBlur(gray, RING_BLUR_KERNEL, 0)
        # Адаптивный порог гасит неравномерность освещения (на видео фон
        # темнее слева и светлее справа).
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            RING_ADAPTIVE_BLOCK_SIZE,
            RING_ADAPTIVE_C,
        )
        # Закрываем разрывы контура, вызванные смазом/шумом камеры.
        kernel = np.ones((RING_CLOSE_KERNEL, RING_CLOSE_KERNEL), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates: list[Marker] = []
        for contour in contours:
            marker = self._score_contour(contour, gray)
            if marker is not None:
                candidates.append(marker)
        if not candidates:
            return None

        # Непрерывность трекинга: если рядом с прошлым положением есть
        # кандидаты, выбираем лучшего только среди них.
        if previous_center is not None:
            close_candidates = [
                marker
                for marker in candidates
                if _distance(marker.center, previous_center) <= MAX_TRACK_JUMP_PX
            ]
            if close_candidates:
                candidates = close_candidates
        return max(candidates, key=lambda marker: marker.score)

    @staticmethod
    def _score_contour(contour: np.ndarray, gray: np.ndarray) -> Marker | None:
        """Проверить контур по геометрическим критериям и вернуть метку."""
        area = cv2.contourArea(contour)
        if not RING_MIN_AREA <= area <= RING_MAX_AREA:
            return None

        left, top, width, height = cv2.boundingRect(contour)
        if not (
            RING_MIN_SIDE <= width <= RING_MAX_SIDE
            and RING_MIN_SIDE <= height <= RING_MAX_SIDE
        ):
            return None

        aspect = width / float(height)
        if not RING_MIN_ASPECT <= aspect <= RING_MAX_ASPECT:
            return None

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0.0:
            return None
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < RING_MIN_CIRCULARITY:
            return None

        center = (left + width // 2, top + height // 2)

        # Проверка «кольца»: внутри метки должно быть заметно светлее,
        # чем на самом кольце. Так отсекаются сплошные тёмные пятна.
        inner_radius = max(2, min(width, height) // RING_INNER_RADIUS_DIVISOR)
        inner_patch = gray[
            max(0, center[1] - inner_radius): center[1] + inner_radius + 1,
            max(0, center[0] - inner_radius): center[0] + inner_radius + 1,
        ]
        if inner_patch.size == 0:
            return None
        inner_mean = float(inner_patch.mean())

        # Маску строим только внутри рамки кандидата — так быстрее.
        local_mask = np.zeros((height, width), np.uint8)
        cv2.drawContours(
            local_mask,
            [contour],
            -1,
            255,
            -1,
            offset=(-left, -top),
        )
        ring_mean = float(
            cv2.mean(gray[top: top + height, left: left + width], mask=local_mask)[0]
        )
        if inner_mean - ring_mean < RING_MIN_INNER_CONTRAST:
            return None

        return Marker(
            center=center,
            bbox=(left, top, width, height),
            score=circularity * area,
            method="ring",
        )


class MarkerDetector:
    """Комбинированный детектор: шаблон ref-point + геометрический запасной."""

    def __init__(
        self,
        template_path: Path,
        method: DetectMethod = DetectMethod.AUTO,
        template_threshold: float = TEMPLATE_MATCH_THRESHOLD,
    ) -> None:
        self._method = method
        self._ring = RingMarkerDetector()
        self._template: TemplateMarkerDetector | None = None
        self._last_center: tuple[int, int] | None = None

        if method in (DetectMethod.AUTO, DetectMethod.TEMPLATE):
            try:
                self._template = TemplateMarkerDetector(
                    template_path, threshold=template_threshold
                )
            except FileNotFoundError:
                if method is DetectMethod.TEMPLATE:
                    raise
                # В режиме auto без эталона можно работать только геометрией.
                print(
                    f"[ПРЕДУПРЕЖДЕНИЕ] Эталон {template_path} не найден, "
                    "template matching отключён."
                )

    def detect(
        self,
        frame: np.ndarray,
        mode: FlipMode,
        flipped: bool,
    ) -> Marker | None:
        """Найти метку на кадре выбранным способом.

        В режиме auto сначала пробуем дешёвый геометрический детектор: на
        приложенном видео метка кольцевая, и он находит её за миллисекунды.
        Если кольца нет — запускаем многомасштабный template matching по
        ref-point.jpg (основной способ из задания).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        marker: Marker | None = None

        if self._method in (DetectMethod.AUTO, DetectMethod.RING):
            marker = self._ring.detect(gray, self._last_center)

        if (
            marker is None
            and self._method in (DetectMethod.AUTO, DetectMethod.TEMPLATE)
            and self._template is not None
        ):
            marker = self._template.detect(gray, mode, flipped)

        if marker is not None:
            self._last_center = marker.center
        return marker

    def note_position(self, center: tuple[int, int]) -> None:
        """Запомнить положение метки без поиска (после переворота кадра)."""
        self._last_center = center


def flip_bbox(
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    mode: FlipMode,
) -> tuple[int, int, int, int]:
    """Пересчитать рамку метки после переворота кадра.

    Отражение переводит прямоугольник в прямоугольник, поэтому координаты
    можно пересчитать точно, без повторного поиска метки на повёрнутом кадре.
    """
    height, width = frame_shape[:2]
    left, top, box_width, box_height = bbox
    if mode is FlipMode.ROT_180:
        return (
            width - left - box_width,
            height - top - box_height,
            box_width,
            box_height,
        )
    if mode is FlipMode.HFLIP:
        return (width - left - box_width, top, box_width, box_height)
    if mode is FlipMode.VFLIP:
        return (left, height - top - box_height, box_width, box_height)
    raise ValueError(f"Неизвестный режим переворота: {mode}")


def flip_marker(
    marker: Marker,
    frame_shape: tuple[int, ...],
    mode: FlipMode,
) -> Marker:
    """Пересчитать найденную метку после переворота кадра."""
    left, top, width, height = flip_bbox(marker.bbox, frame_shape, mode)
    return Marker(
        center=(left + width // 2, top + height // 2),
        bbox=(left, top, width, height),
        score=marker.score,
        method=marker.method,
    )


def apply_flip(frame: np.ndarray, mode: FlipMode) -> np.ndarray:
    """Перевернуть кадр согласно выбранному режиму."""
    if mode is FlipMode.ROT_180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if mode is FlipMode.HFLIP:
        return cv2.flip(frame, 1)
    if mode is FlipMode.VFLIP:
        return cv2.flip(frame, 0)
    raise ValueError(f"Неизвестный режим переворота: {mode}")


def _distance(point_a: tuple[int, int], point_b: tuple[int, int]) -> float:
    """Евклидово расстояние между двумя точками в пикселях."""
    return float(np.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1]))


def _draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = COLOR_TEXT,
    scale: float = FONT_SCALE,
) -> None:
    """Написать текст без обводки (используется поверх тёмной подложки HUD)."""
    cv2.putText(
        image,
        text,
        origin,
        FONT,
        scale,
        color,
        FONT_THICKNESS,
        cv2.LINE_AA,
    )


def _draw_label_with_background(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = COLOR_TEXT,
    scale: float = FONT_SCALE,
) -> None:
    """Написать текст на полупрозрачной тёмной подложке для читаемости.

    Двухпроходный вариант «чёрная обводка + текст» здесь не используется:
    в OpenCV 5.x ширина глифов зависит от толщины, и вторая строка уезжает
    относительно первой.
    """
    (text_width, text_height), baseline = cv2.getTextSize(
        text, FONT, scale, FONT_THICKNESS
    )
    left = max(0, origin[0] - HUD_PADDING // 2)
    top = max(0, origin[1] - text_height - HUD_PADDING // 2)
    right = min(image.shape[1], origin[0] + text_width + HUD_PADDING)
    bottom = min(image.shape[0], origin[1] + baseline + HUD_PADDING // 2)

    overlay = image.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0.0, image)
    cv2.putText(
        image,
        text,
        origin,
        FONT,
        scale,
        color,
        FONT_THICKNESS,
        cv2.LINE_AA,
    )


def annotate_frame(
    frame: np.ndarray,
    result: FrameResult,
    square: CentralSquare,
    mode: FlipMode,
    source_label: str,
    total_frames: int = 0,
) -> np.ndarray:
    """Нарисовать рамку метки, её центр, центральный квадрат и служебный HUD."""
    output = frame.copy()

    # Центральный квадрат рисуем всегда — по нему видно, куда должна попасть метка.
    cv2.rectangle(
        output,
        (square.left, square.top),
        (square.right, square.bottom),
        COLOR_SQUARE,
        SQUARE_THICKNESS,
    )

    # Рамка метки и её центр: зелёный цвет вне квадрата, оранжевый — внутри.
    if result.marker is not None:
        left, top, width, height = result.marker.bbox
        color = COLOR_MARKER_INSIDE if result.inside else COLOR_MARKER
        cv2.rectangle(
            output,
            (left, top),
            (left + width, top + height),
            color,
            MARKER_BOX_THICKNESS,
        )
        cv2.drawMarker(
            output,
            result.marker.center,
            color,
            cv2.MARKER_CROSS,
            MARKER_CROSS_SIZE,
            1,
        )
        cv2.circle(output, result.marker.center, MARKER_DOT_RADIUS, color, -1)
    else:
        # Метка потеряна — сообщаем об этом прямо на кадре.
        text = "marker not found"
        (text_width, text_height), _ = cv2.getTextSize(
            text, FONT, FONT_SCALE, FONT_THICKNESS
        )
        origin = (
            (output.shape[1] - text_width) // 2,
            square.top - text_height - HUD_PADDING,
        )
        _draw_label_with_background(output, text, origin, COLOR_LOST)

    # Служебные строки: источник, номер кадра, координаты центра, состояние правила.
    marker_text = "not found"
    if result.marker is not None:
        if result.marker.method == "template":
            # У template matching score — нормированная корреляция 0..1.
            marker_text = f"template score {result.marker.score:.2f}"
        else:
            # У геометрического детектора score условный, в HUD он не нужен.
            marker_text = "ring (geometric)"
    center_text = str(result.marker.center) if result.marker is not None else "-"
    inside_text = "YES" if result.inside else "no"
    if result.marker is None:
        # Метка потеряна: показываем состояние, которое удерживает правило.
        inside_text += " (last known)"
    lines = [
        f"Lab {LAB_NUMBER} | variant {VARIANT} | {source_label}",
        f"frame {result.index + 1}/{total_frames if total_frames else '?'}"
        f"   marker: {marker_text}",
        f"center: {center_text}   inside 150x150: {inside_text}",
        f"flipped: {'yes' if result.flipped else 'no'} "
        f"({FLIP_MODE_TITLES[mode]})   flips: {result.flip_count}",
    ]

    # Полупрозрачная подложка под текст: HUD остаётся читаемым на светлом фоне.
    sizes = [
        cv2.getTextSize(line, FONT, FONT_SCALE, FONT_THICKNESS)[0]
        for line in lines
    ]
    text_width = max(width for width, _ in sizes)
    text_height = sum(height for _, height in sizes) + HUD_LINE_GAP * (len(lines) - 1)
    overlay = output.copy()
    cv2.rectangle(
        overlay,
        (HUD_PADDING, HUD_PADDING),
        (HUD_PADDING * 2 + text_width, HUD_PADDING * 2 + text_height),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(overlay, 0.55, output, 0.45, 0.0, output)

    text_y = HUD_PADDING * 2
    for line, (_, line_height) in zip(lines, sizes):
        text_y += line_height
        _draw_text(output, line, (HUD_PADDING * 2, text_y))
        text_y += HUD_LINE_GAP

    # Отдельная заметная надпись в момент переворота.
    if result.flipped_now:
        flip_text = f"FRAME FLIPPED (total {result.flip_count})"
        (flip_width, flip_height), _ = cv2.getTextSize(
            flip_text, FONT, FONT_SCALE * 1.2, FONT_THICKNESS + 1
        )
        flip_origin = (
            (output.shape[1] - flip_width) // 2,
            square.top - flip_height - HUD_PADDING,
        )
        _draw_label_with_background(
            output,
            flip_text,
            flip_origin,
            COLOR_FLIP,
            scale=FONT_SCALE * 1.2,
        )

    return output


def process_frame(
    frame: np.ndarray,
    index: int,
    detector: MarkerDetector,
    square: CentralSquare,
    state: FlipState,
    mode: FlipMode,
    source_label: str = "",
    total_frames: int = 0,
) -> tuple[np.ndarray, FrameResult]:
    """Обработать один кадр целиком: переворот, поиск метки, правило, разметка."""
    # 1. Приводим кадр к текущей ориентации (переворот мог случиться раньше).
    if state.flipped:
        frame = apply_flip(frame, mode)

    # 2. Ищем метку на уже ориентированном кадре.
    marker = detector.detect(frame, mode, state.flipped)

    # 3. Проверяем попадание центра метки в центральный квадрат. Если метка
    #    потеряна, сохраняем прошлое состояние: кратковременная потеря не должна
    #    считаться «выходом из квадрата» и вызывать лишний переворот.
    if marker is not None:
        inside = square.contains(marker.center)
    else:
        inside = state.inside_previous

    # 4. Правило варианта 10: вход в квадрат переворачивает кадр.
    flipped_now = state.register(inside)
    if flipped_now:
        # Кадр переворачиваем сразу, в этом же кадре. Рамку метки пересчитываем
        # точным отражением координат, а не повторным поиском: повторный поиск
        # на границе квадрата давал бы дрожание в 1-2 пикселя и лишние
        # срабатывания правила.
        frame = apply_flip(frame, mode)
        if marker is not None:
            marker = flip_marker(marker, frame.shape, mode)
            detector.note_position(marker.center)
        # inside менять не нужно: квадрат симметричен относительно центра,
        # поэтому зеркальная точка остаётся внутри (или снаружи) так же.

    result = FrameResult(
        index=index,
        marker=marker,
        inside=inside,
        flipped_now=flipped_now,
        flipped=state.flipped,
        flip_count=state.flip_count,
    )
    annotated = annotate_frame(
        frame,
        result,
        square,
        mode,
        source_label,
        total_frames,
    )
    return annotated, result


def open_capture(source: str) -> tuple[cv2.VideoCapture, str]:
    """Открыть камеру (source = "0", "1", ...) или видеофайл; вернуть поток и метку."""
    source = source.strip()
    if source.isdigit():
        capture = cv2.VideoCapture(int(source))
        label = f"camera {source}"
    else:
        path = resolve_path(Path(source))
        if not path.is_file():
            raise RuntimeError(f"Видеофайл не найден: {path}")
        capture = cv2.VideoCapture(str(path))
        label = path.name

    if not capture.isOpened():
        raise RuntimeError(f"Не удалось открыть источник видео: {source}")
    return capture, label


def configure_console() -> None:
    """Включить UTF-8 для стандартного вывода.

    В консоли Windows кодировка по умолчанию может не совпадать с UTF-8,
    из-за чего русский текст в отчёте программы превращается в «кракозябры».
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            # Поток может быть уже закрыт или перенаправлен — это не критично.
            pass


def resolve_path(path: Path) -> Path:
    """Вернуть абсолютный путь: относительные пути считаются от каталога Lab-8."""
    if path.is_absolute():
        return path
    return LAB_DIR / path


def create_video_writer(
    path: Path,
    fps: float,
    frame_size: tuple[int, int],
) -> cv2.VideoWriter | None:
    """Создать VideoWriter; вернуть None, если кодек недоступен."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*VIDEO_FOURCC),
        fps,
        frame_size,
    )
    if not writer.isOpened():
        print(f"[ПРЕДУПРЕЖДЕНИЕ] Не удалось открыть VideoWriter: {path}")
        writer.release()
        return None
    return writer


def save_montage(
    items: list[tuple[str, np.ndarray]],
    output_path: Path,
    columns: int,
) -> Path | None:
    """Собрать сетку кадров с подписями и сохранить её в файл."""
    if not items:
        return None

    panels: list[tuple[str, np.ndarray]] = []
    for caption, image in items:
        height, width = image.shape[:2]
        scale = MONTAGE_PANEL_WIDTH / float(width)
        panel = cv2.resize(
            image,
            (MONTAGE_PANEL_WIDTH, int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        panels.append((caption, panel))

    columns = max(1, min(columns, len(panels)))
    rows = math.ceil(len(panels) / columns)
    panel_height = max(panel.shape[0] for _, panel in panels)
    cell_width = MONTAGE_PANEL_WIDTH + MONTAGE_GAP * 2
    cell_height = panel_height + MONTAGE_CAPTION_HEIGHT + MONTAGE_GAP * 2
    canvas = np.full(
        (rows * cell_height, columns * cell_width, 3),
        MONTAGE_BACKGROUND,
        dtype=np.uint8,
    )

    for position, (caption, panel) in enumerate(panels):
        row, column = divmod(position, columns)
        left = column * cell_width + MONTAGE_GAP
        top = row * cell_height + MONTAGE_GAP
        canvas[top: top + panel.shape[0], left: left + panel.shape[1]] = panel
        cv2.putText(
            canvas,
            caption,
            (left, top + panel.shape[0] + 17),
            FONT,
            MONTAGE_CAPTION_SCALE,
            COLOR_TEXT,
            1,
            cv2.LINE_AA,
        )

    return write_image(output_path, canvas)


def write_image(path: Path, image: np.ndarray) -> Path:
    """Сохранить изображение и проверить, что запись удалась."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Не удалось сохранить изображение: {path}")
    return path


def run_media(args: argparse.Namespace) -> int:
    """Обработать видеофайл или поток с камеры по правилу варианта 10."""
    try:
        capture, source_label = open_capture(args.source)
    except RuntimeError as error:
        print(f"[ОШИБКА] {error}")
        return 2

    # Первый кадр читаем сразу: по нему узнаём реальный размер кадра
    # (у камеры свойства CAP_PROP_FRAME_WIDTH/HEIGHT могут быть нулевыми).
    is_first_frame_read, frame = capture.read()
    if not is_first_frame_read or frame is None:
        capture.release()
        print("[ОШИБКА] Не удалось прочитать ни одного кадра из источника.")
        return 2

    height, width = frame.shape[:2]
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 1.0:
        fps = DEFAULT_FPS
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    is_camera = args.source.strip().isdigit()

    square = CentralSquare.for_frame(width, height, CENTER_SQUARE_SIDE)
    mode = FlipMode(args.flip_mode)
    method = DetectMethod(args.method)
    try:
        detector = MarkerDetector(
            resolve_path(Path(args.template)),
            method=method,
            template_threshold=args.template_threshold,
        )
    except FileNotFoundError as error:
        capture.release()
        print(f"[ОШИБКА] {error}")
        return 2

    output_dir = resolve_path(Path(args.output_dir))
    video_path: Path | None = None
    if not args.no_video:
        if args.video_out:
            video_path = resolve_path(Path(args.video_out))
        elif not is_camera:
            # Для файла имя результата образуется от имени источника.
            video_path = output_dir / f"task2_tracking_{Path(args.source).stem}.mp4"
        # Для камеры видео по умолчанию не пишем: длительность неизвестна.

    writer = create_video_writer(video_path, fps, (width, height)) if video_path else None

    state = FlipState()
    stats = {
        "frames": 0,
        "found": 0,
        "not_found": 0,
        "inside": 0,
        "flips": 0,
    }
    methods: Counter[str] = Counter()
    flip_moments: list[tuple[str, np.ndarray]] = []
    strip_items: list[tuple[str, np.ndarray]] = []
    strip_stride = max(1, total_frames // STRIP_FRAME_COUNT) if total_frames else 90

    gui_available = True
    index = 0
    while frame is not None:
        annotated, result = process_frame(
            frame,
            index,
            detector,
            square,
            state,
            mode,
            source_label=source_label,
            total_frames=total_frames,
        )

        if writer is not None:
            writer.write(annotated)

        # Статистика по кадрам.
        stats["frames"] += 1
        if result.marker is not None:
            stats["found"] += 1
            methods[result.marker.method] += 1
        else:
            stats["not_found"] += 1
        if result.inside:
            stats["inside"] += 1
        if result.flipped_now:
            stats["flips"] += 1
            if len(flip_moments) < FLIP_MONTAGE_LIMIT:
                flip_moments.append(
                    (
                        f"frame {index + 1}, flip #{result.flip_count}",
                        annotated,
                    )
                )

        if len(strip_items) < STRIP_FRAME_COUNT and index % strip_stride == 0:
            strip_items.append((f"frame {index + 1}", annotated))

        # Показ в окне — только по запросу и только при доступном GUI.
        if args.show and gui_available:
            try:
                cv2.imshow(WINDOW_NAME, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error as error:
                gui_available = False
                print(
                    "[ПРЕДУПРЕЖДЕНИЕ] Показ окон недоступен (headless OpenCV): "
                    f"{str(error).splitlines()[0]}"
                )

        index += 1
        if args.max_frames and index >= args.max_frames:
            break

        is_read, frame = capture.read()
        if not is_read:
            frame = None

    capture.release()
    if writer is not None:
        writer.release()
    if args.show and gui_available:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    # Демонстрационные картинки: моменты переворота и несколько кадров подряд.
    flip_montage_path = save_montage(
        flip_moments,
        output_dir / "task2_flip_moments.png",
        columns=3,
    )
    strip_path = save_montage(
        strip_items,
        output_dir / "task2_tracking_strip.png",
        columns=STRIP_FRAME_COUNT,
    )

    # Итоговый отчёт в консоль.
    found_rate = 100.0 * stats["found"] / max(1, stats["frames"])
    method_text = ", ".join(
        f"{name}={count}" for name, count in sorted(methods.items())
    ) or "нет"
    print("=" * 64)
    print(f"[ЗАДАНИЕ 2] лабораторная №{LAB_NUMBER}, вариант {VARIANT}")
    print(
        f"[ЗАДАНИЕ 2] источник: {source_label} "
        f"({width}x{height} px, {fps:.1f} FPS)"
    )
    print(f"[ЗАДАНИЕ 2] способ поиска метки: {method.value} ({method_text})")
    print(
        f"[ЗАДАНИЕ 2] центральный квадрат: left={square.left}, "
        f"top={square.top}, {square.side}x{square.side} px"
    )
    print(f"[ЗАДАНИЕ 2] кадров обработано: {stats['frames']}")
    print(
        f"[ЗАДАНИЕ 2] метка найдена: {stats['found']} "
        f"({found_rate:.1f}%), не найдена: {stats['not_found']}"
    )
    print(f"[ЗАДАНИЕ 2] кадров с меткой внутри квадрата: {stats['inside']}")
    print(f"[ЗАДАНИЕ 2] переворотов кадра: {stats['flips']}")
    if writer is not None and video_path is not None:
        print(f"[ЗАДАНИЕ 2] размеченное видео: {video_path}")
    if flip_montage_path is not None:
        print(f"[ЗАДАНИЕ 2] монтаж моментов переворота: {flip_montage_path}")
    if strip_path is not None:
        print(f"[ЗАДАНИЕ 2] полоса кадров: {strip_path}")
    print("=" * 64)
    return 0


def make_synthetic_frame(
    width: int,
    height: int,
    center: tuple[int, int],
    radius: int = SYNTHETIC_RING_RADIUS,
    thickness: int = SYNTHETIC_RING_THICKNESS,
) -> np.ndarray:
    """Нарисовать синтетический кадр с кольцевой меткой в заданном центре."""
    frame = np.full(
        (height, width, 3), SYNTHETIC_BACKGROUND, dtype=np.uint8
    )
    cv2.circle(frame, center, radius, SYNTHETIC_MARKER_COLOR, thickness)
    return frame


def run_self_test() -> int:
    """Самопроверка без камеры: геометрия, правило переворота и детекторы."""
    failures: list[str] = []
    checks = 0

    def check(name: str, condition: bool, details: str = "") -> None:
        """Зафиксировать результат одной проверки."""
        nonlocal checks
        checks += 1
        status = "OK  " if condition else "FAIL"
        suffix = f" ({details})" if details else ""
        print(f"[SELF-TEST] {status} {name}{suffix}")
        if not condition:
            failures.append(name)

    print("[SELF-TEST] Проверка без камеры: синтетические кадры и правило варианта 10")

    # 1. Геометрия центрального квадрата.
    square = CentralSquare.for_frame(640, 480, CENTER_SQUARE_SIDE)
    check(
        "квадрат 150x150 ровно по центру кадра 640x480",
        square.rect == (245, 165, 150, 150),
        f"rect={square.rect}",
    )
    check("центр кадра (320, 240) внутри квадрата", square.contains((320, 240)))
    check("точка (244, 165) снаружи квадрата", not square.contains((244, 165)))
    check("точка (245, 165) на границе квадрата", square.contains((245, 165)))
    check(
        "правый нижний угол (395, 315) на границе квадрата",
        square.contains((395, 315)),
    )
    check(
        "отражение точки (327, 165) -> (313, 315) не меняет попадание",
        square.contains((327, 165)) and square.contains((313, 315)),
    )

    # 2. Правило переворота: срабатывает по входу, а не каждый кадр.
    state = FlipState()
    sequence = [False, False, True, True, False, True]
    events = [state.register(flag) for flag in sequence]
    check(
        "переворот только при входе метки в квадрат",
        events == [False, False, True, False, False, True],
        f"events={events}",
    )
    check(
        "счётчик переворотов равен 2",
        state.flip_count == 2,
        f"flip_count={state.flip_count}",
    )
    check(
        "после двух переворотов ориентация исходная",
        state.flipped is False,
    )

    # 3. Template-детектор на синтетической сцене с настоящим ref-point.jpg.
    template_path = resolve_path(Path(DEFAULT_TEMPLATE_PATH))
    template_bgr = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
    check(
        "эталон ref-point.jpg читается",
        template_bgr is not None,
        str(template_path),
    )
    if template_bgr is not None:
        paste_scale = 0.75
        resized = cv2.resize(
            template_bgr,
            None,
            fx=paste_scale,
            fy=paste_scale,
            interpolation=cv2.INTER_AREA,
        )
        top, left = 150, 350
        expected_center = (
            left + resized.shape[1] // 2,
            top + resized.shape[0] // 2,
        )

        scene = np.full((480, 640, 3), 200, dtype=np.uint8)
        # Лёгкий шум, чтобы сцена не была идеально однородной.
        noise = np.random.default_rng(0).normal(
            0.0, 3.0, scene.shape
        ).astype(np.int16)
        scene = np.clip(
            scene.astype(np.int16) + noise, 0, 255
        ).astype(np.uint8)
        scene[top: top + resized.shape[0], left: left + resized.shape[1]] = resized

        template_detector = TemplateMarkerDetector(template_path)
        found = template_detector.detect(
            cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY),
            FlipMode.ROT_180,
            flipped=False,
        )
        check(
            "template находит ref-point на синтетической сцене",
            found is not None
            and _distance(found.center, expected_center) <= 4.0
            and found.score >= TEMPLATE_MATCH_THRESHOLD,
            "нет"
            if found is None
            else f"center={found.center}, score={found.score:.2f}",
        )

        # Метка, зеркально отражённая вместе с кадром, тоже должна находиться:
        # детектор переворачивает эталон под текущее состояние кадра.
        mirrored = cv2.flip(template_bgr, 1)
        mirrored = cv2.resize(
            mirrored,
            None,
            fx=paste_scale,
            fy=paste_scale,
            interpolation=cv2.INTER_AREA,
        )
        mirror_scene = np.full((480, 640, 3), 200, dtype=np.uint8)
        mirror_scene[
            top: top + mirrored.shape[0], left: left + mirrored.shape[1]
        ] = mirrored
        mirror_detector = TemplateMarkerDetector(template_path)
        found_mirror = mirror_detector.detect(
            cv2.cvtColor(mirror_scene, cv2.COLOR_BGR2GRAY),
            FlipMode.HFLIP,
            flipped=True,
        )
        check(
            "template находит зеркальную метку после hflip",
            found_mirror is not None
            and found_mirror.score >= TEMPLATE_MATCH_THRESHOLD,
            "нет"
            if found_mirror is None
            else f"score={found_mirror.score:.2f}",
        )

    # 4. Геометрический детектор на синтетическом кольце.
    ring_center = (200, 300)
    ring_frame = make_synthetic_frame(640, 480, ring_center)
    ring_detector = RingMarkerDetector()
    ring_found = ring_detector.detect(
        cv2.cvtColor(ring_frame, cv2.COLOR_BGR2GRAY)
    )
    check(
        "ring находит кольцевую метку на синтетической сцене",
        ring_found is not None
        and _distance(ring_found.center, ring_center) <= 3.0,
        "нет" if ring_found is None else f"center={ring_found.center}",
    )

    # 4б. Защита от ложных срабатываний template matching: на кадре только
    # с кольцевой меткой (без ref-point) шаблон не должен ничего находить.
    if template_bgr is not None:
        ring_scene_gray = cv2.cvtColor(ring_frame, cv2.COLOR_BGR2GRAY)
        false_positive = TemplateMarkerDetector(template_path).detect(
            ring_scene_gray,
            FlipMode.ROT_180,
            flipped=False,
        )
        check(
            "template не даёт ложных срабатываний на кольцевой метке",
            false_positive is None,
            "нет"
            if false_positive is None
            else f"ложный центр={false_positive.center}, "
            f"score={false_positive.score:.2f}",
        )
        empty_background = np.full((480, 640), 200, dtype=np.uint8)
        empty_false_positive = TemplateMarkerDetector(template_path).detect(
            empty_background,
            FlipMode.ROT_180,
            flipped=False,
        )
        check(
            "template не находит метку на однотонном фоне",
            empty_false_positive is None,
            "нет" if empty_false_positive is None else "ложное срабатывание",
        )

    # 5. Полный проход обработки кадров: перевороты на входах в квадрат.
    detector = MarkerDetector(
        template_path,
        method=DetectMethod.RING,
    )
    state = FlipState()
    positions = [(100, 100), (320, 240), (320, 240), (100, 100), (320, 240)]
    flip_events: list[bool] = []
    inside_events: list[bool] = []
    for index, position in enumerate(positions):
        frame = make_synthetic_frame(640, 480, position)
        annotated, result = process_frame(
            frame,
            index,
            detector,
            square,
            state,
            FlipMode.ROT_180,
            source_label="self-test",
        )
        flip_events.append(result.flipped_now)
        inside_events.append(result.inside)
        if annotated.shape != frame.shape:
            check("размер размеченного кадра не изменился", False)
            break
    else:
        check(
            "полный проход: перевороты на 2-м и 5-м кадрах",
            flip_events == [False, True, False, False, True],
            f"flips={flip_events}",
        )
        check(
            "метка засчитана внутри квадрата только в центре",
            inside_events == [False, True, True, False, True],
            f"inside={inside_events}",
        )
        check(
            "после двух переворотов кадр снова в исходной ориентации",
            state.flipped is False and state.flip_count == 2,
            f"flipped={state.flipped}, flips={state.flip_count}",
        )
        check("размер размеченного кадра не изменился", True)

    print("-" * 64)
    if failures:
        print(f"[SELF-TEST] ПРОВАЛЕНО проверок: {len(failures)} из {checks}")
        for name in failures:
            print(f"[SELF-TEST]   - {name}")
        return 1
    print(f"[SELF-TEST] ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ: {checks} из {checks}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разобрать аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description=(
            f"Лабораторная работа №{LAB_NUMBER}, вариант {VARIANT}: трекинг метки "
            "и переворот кадра при попадании метки в центральный квадрат 150x150."
        )
    )
    parser.add_argument(
        "--source",
        default="sample.mp4",
        help=(
            "видеофайл (например, sample.mp4) или индекс камеры "
            "(0, 1, ...); по умолчанию sample.mp4"
        ),
    )
    parser.add_argument(
        "--template",
        default=DEFAULT_TEMPLATE_PATH,
        help="путь к эталону метки (по умолчанию ref-point.jpg)",
    )
    parser.add_argument(
        "--method",
        choices=[method.value for method in DetectMethod],
        default=DetectMethod.AUTO.value,
        help="способ поиска метки: auto, template или ring",
    )
    parser.add_argument(
        "--template-threshold",
        type=float,
        default=TEMPLATE_MATCH_THRESHOLD,
        help=f"порог template matching (по умолчанию {TEMPLATE_MATCH_THRESHOLD})",
    )
    parser.add_argument(
        "--flip-mode",
        choices=[mode.value for mode in FlipMode],
        default=FlipMode.ROT_180.value,
        help=(
            "как переворачивать кадр: rot180 (поворот на 180°, по умолчанию), "
            "hflip или vflip"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="каталог для сохранения результатов (по умолчанию output)",
    )
    parser.add_argument(
        "--video-out",
        default=None,
        help="явный путь для размеченного видео",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="не записывать размеченное видео (только кадры-иллюстрации)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="обработать только первые N кадров (0 — все)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="показывать окно с обработкой (нужен GUI-вариант OpenCV)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="выполнить самопроверку без камеры и выйти",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Точка входа задания 2."""
    configure_console()
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    try:
        return run_media(args)
    except KeyboardInterrupt:
        # Для камеры поток бесконечный: даём корректно выйти по Ctrl+C.
        print("\n[ЗАДАНИЕ 2] Остановлено пользователем (Ctrl+C).")
        return 130


if __name__ == "__main__":
    sys.exit(main())
