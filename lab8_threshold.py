"""Лабораторная работа №8 «Работа с OpenCV», вариант 10 — Задание 1.

Тема задания: пороговая фильтрация изображения.
Требование варианта 10 (README.md, таблица вариантов):
    «Пороговая фильтрация (порог 150)».

Что реализовано:
    1) чтение изображения ``images/variant-10.jpg``;
    2) перевод изображения в полутоновой вид (файл хранится как 3-канальный BGR,
       поэтому приведение к одному каналу выполняется явно);
    3) бинарная пороговая фильтрация ``cv2.threshold`` с порогом 150:
       пиксели со значением больше 150 становятся белыми (255), остальные —
       чёрными (0);
    4) сохранение исходного изображения, полутоновой версии, результата
       фильтрации и картинки-сравнения «до/после»;
    5) показ окон с изображениями по флагу ``--show`` (нужен GUI-вариант
       OpenCV; в headless-сборке окна недоступны, программа сообщает об этом
       и продолжает работу).

Как запускать (из каталога Lab-8 или из любого другого — пути считаются
относительно каталога скрипта)::

    python lab8_threshold.py
    python lab8_threshold.py --show
    python lab8_threshold.py --threshold 150 --output-dir output
    python lab8_threshold.py --input images/variant-10.jpg

Результаты по умолчанию складываются в каталог ``output``:
    task1_variant10_original.png    — точная копия исходного изображения;
    task1_variant10_grayscale.png   — полутоновая версия (вход фильтра);
    task1_variant10_binary.png      — результат пороговой фильтрации;
    task1_variant10_comparison.png  — сравнение «исходное | после порога».
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Константы: магические числа вынесены сюда, чтобы их было видно и легко менять.
# ---------------------------------------------------------------------------
LAB_NUMBER: int = 8
VARIANT: int = 10

# Порог по заданию варианта 10 — 150 (градаций яркости из 255).
DEFAULT_THRESHOLD: int = 150
# Максимальное значение пикселя для 8-битного изображения OpenCV.
MAX_PIXEL_VALUE: int = 255
# Тип порога: всё, что ярче порога, — белое (255), остальное — чёрное (0).
THRESHOLD_TYPE: int = cv2.THRESH_BINARY

# Пути по умолчанию считаются от каталога самого скрипта, а не от текущего
# рабочего каталога, чтобы программу можно было запускать откуда угодно.
LAB_DIR: Path = Path(__file__).resolve().parent
DEFAULT_INPUT: Path = Path("images") / "variant-10.jpg"
DEFAULT_OUTPUT_DIR: Path = Path("output")

# Оформление картинки-сравнения.
COMPARISON_PANEL_WIDTH: int = 640   # ширина каждой половины сравнения, px
COMPARISON_HEADER_HEIGHT: int = 44  # высота полосы с подписями, px
COMPARISON_BACKGROUND: tuple[int, int, int] = (32, 32, 32)  # цвет фона (BGR)
COMPARISON_DIVIDER_COLOR: tuple[int, int, int] = (200, 200, 200)
TEXT_COLOR: tuple[int, int, int] = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE: float = 0.6
FONT_THICKNESS: int = 1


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


def load_image(path: Path) -> np.ndarray:
    """Прочитать цветное изображение с диска и проверить, что файл открылся."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"Не удалось прочитать изображение: {path}. "
            "Проверьте путь и целостность файла."
        )
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Перевести изображение BGR в полутоновой вид (один канал яркости)."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def threshold_image(
    grayscale: np.ndarray,
    threshold: int = DEFAULT_THRESHOLD,
) -> np.ndarray:
    """Применить бинарную пороговую фильтрацию к полутоновому изображению.

    Пиксели со значением больше ``threshold`` получают 255 (белый), остальные —
    0 (чёрный). Возвращается только матрица результата: возвращаемое значение
    ``cv2.threshold`` (тот же порог) нам не нужно.
    """
    _, binary = cv2.threshold(
        grayscale,
        threshold,
        MAX_PIXEL_VALUE,
        THRESHOLD_TYPE,
    )
    return binary


def write_image(path: Path, image: np.ndarray) -> Path:
    """Сохранить изображение и убедиться, что запись действительно произошла."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Не удалось сохранить изображение: {path}")
    return path


def put_label(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
) -> None:
    """Написать белую подпись на тёмной шапке картинки-сравнения.

    Подпись рисуется один раз: двухпроходная «тень + текст» в OpenCV 5.x
    смещает вторую строку относительно первой, потому что ширина глифов
    зависит от толщины обводки.
    """
    cv2.putText(
        image,
        text,
        origin,
        FONT,
        FONT_SCALE,
        TEXT_COLOR,
        FONT_THICKNESS,
        cv2.LINE_AA,
    )


def build_comparison(
    original: np.ndarray,
    binary: np.ndarray,
    threshold: int,
    source_name: str,
) -> np.ndarray:
    """Собрать картинку «исходное изображение | результат порога» с подписями."""
    height, width = original.shape[:2]
    # Приводим обе половины к одинаковой ширине, чтобы сравнение было честным.
    scale = COMPARISON_PANEL_WIDTH / float(width)
    panel_height = int(round(height * scale))

    left_panel = cv2.resize(
        original,
        (COMPARISON_PANEL_WIDTH, panel_height),
        interpolation=cv2.INTER_AREA,
    )
    # Для бинарного результата используем NEAREST, чтобы не размывать границы.
    right_panel = cv2.resize(
        binary,
        (COMPARISON_PANEL_WIDTH, panel_height),
        interpolation=cv2.INTER_NEAREST,
    )
    right_panel_bgr = cv2.cvtColor(right_panel, cv2.COLOR_GRAY2BGR)

    canvas = np.full(
        (panel_height + COMPARISON_HEADER_HEIGHT, COMPARISON_PANEL_WIDTH * 2, 3),
        COMPARISON_BACKGROUND,
        dtype=np.uint8,
    )
    canvas[COMPARISON_HEADER_HEIGHT:, :COMPARISON_PANEL_WIDTH] = left_panel
    canvas[COMPARISON_HEADER_HEIGHT:, COMPARISON_PANEL_WIDTH:] = right_panel_bgr

    put_label(
        canvas,
        f"source: {source_name} ({width}x{height} px)",
        (10, 30),
    )
    put_label(
        canvas,
        f"threshold {threshold}: THRESH_BINARY",
        (COMPARISON_PANEL_WIDTH + 10, 30),
    )
    # Вертикальная линия-разделитель.
    cv2.line(
        canvas,
        (COMPARISON_PANEL_WIDTH, 0),
        (COMPARISON_PANEL_WIDTH, canvas.shape[0]),
        COMPARISON_DIVIDER_COLOR,
        1,
    )
    return canvas


def show_images(windows: dict[str, np.ndarray]) -> bool:
    """Показать окна с изображениями; вернуть True, если GUI доступен.

    В headless-сборке OpenCV ``cv2.imshow``/``cv2.waitKey`` бросают cv2.error.
    Это не ошибка логики программы, поэтому перехватываем её, сообщаем
    пользователю и продолжаем работу (файлы уже сохранены).
    """
    try:
        for title, image in windows.items():
            cv2.imshow(title, image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return True
    except cv2.error as error:
        print(
            "[ПРЕДУПРЕЖДЕНИЕ] Показ окон недоступен: установлена headless-сборка "
            "OpenCV (или нет графической сессии). Результаты сохранены в файлы."
        )
        print(f"             Техническая причина: {str(error).splitlines()[0]}")
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разобрать аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description=(
            f"Лабораторная работа №{LAB_NUMBER}, вариант {VARIANT}: "
            f"пороговая фильтрация (порог {DEFAULT_THRESHOLD})."
        )
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="путь к исходному изображению (по умолчанию images/variant-10.jpg)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_THRESHOLD,
        help=f"порог яркости 0..255 (по умолчанию {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="каталог для сохранения результатов (по умолчанию output)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="показать окна с изображениями (требуется GUI-сборка OpenCV)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Точка входа задания 1: прочитать, отфильтровать, сохранить, показать."""
    configure_console()
    args = parse_args(argv)

    if not 0 <= args.threshold <= MAX_PIXEL_VALUE:
        print(f"[ОШИБКА] Порог должен быть в диапазоне 0..{MAX_PIXEL_VALUE}.")
        return 2

    input_path = resolve_path(Path(args.input))
    output_dir = resolve_path(Path(args.output_dir))

    try:
        original = load_image(input_path)
    except FileNotFoundError as error:
        print(f"[ОШИБКА] {error}")
        return 2

    grayscale = to_grayscale(original)
    binary = threshold_image(grayscale, args.threshold)

    # Доля белых пикселей — простая численная проверка, что фильтр сработал
    # не «всё белое» и не «всё чёрное».
    white_share = float((binary > 0).mean() * 100.0)

    paths: dict[str, Path] = {
        "original": output_dir / "task1_variant10_original.png",
        "grayscale": output_dir / "task1_variant10_grayscale.png",
        "binary": output_dir / "task1_variant10_binary.png",
        "comparison": output_dir / "task1_variant10_comparison.png",
    }
    try:
        write_image(paths["original"], original)
        write_image(paths["grayscale"], grayscale)
        write_image(paths["binary"], binary)
        write_image(
            paths["comparison"],
            build_comparison(original, binary, args.threshold, input_path.name),
        )
    except OSError as error:
        print(f"[ОШИБКА] {error}")
        return 2

    height, width = original.shape[:2]
    print(f"[ЗАДАНИЕ 1] лабораторная №{LAB_NUMBER}, вариант {VARIANT}")
    print(f"[ЗАДАНИЕ 1] исходное изображение: {input_path} ({width}x{height} px)")
    print(
        f"[ЗАДАНИЕ 1] порог: {args.threshold}, тип: THRESH_BINARY "
        f"(> порога -> 255, иначе -> 0)"
    )
    print(f"[ЗАДАНИЕ 1] белых пикселей после порога: {white_share:.1f}%")
    for name, path in paths.items():
        print(f"[ЗАДАНИЕ 1] сохранено ({name}): {path}")

    if args.show:
        # Окна показываем после сохранения: даже без GUI результат уже на диске.
        show_images(
            {
                "Original": original,
                f"Threshold {args.threshold}": binary,
                "Comparison": build_comparison(
                    original, binary, args.threshold, input_path.name
                ),
            }
        )
    else:
        print(
            "[ЗАДАНИЕ 1] окна не запрашивались; чтобы показать изображения, "
            "запустите с флагом --show"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
