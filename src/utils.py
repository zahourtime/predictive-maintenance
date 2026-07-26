"""
Вспомогательные утилиты проекта Predictive Maintenance.

Содержит:
- пути к ключевым директориям проекта (pathlib, без хардкода);
- настройку логирования;
- проверку наличия файлов;
- утилиты для сохранения/загрузки артефактов.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

import joblib


def get_project_root() -> Path:
    """
    Возвращает корневую директорию проекта Predictive Maintenance.

    Корень определяется относительно расположения данного файла (src/utils.py).

    Returns:
        Path: абсолютный путь к корню проекта.
    """
    # src/utils.py -> src -> project root
    return Path(__file__).resolve().parent.parent


def get_data_path(filename: str = "ai4i2020.csv") -> Path:
    """
    Возвращает путь к файлу данных.

    Args:
        filename: имя CSV-файла в папке data/.

    Returns:
        Path: путь к файлу датасета.
    """
    return get_project_root() / "data" / filename


def get_models_dir() -> Path:
    """Возвращает директорию для сохранения обученных моделей."""
    path = get_project_root() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_figures_dir() -> Path:
    """Возвращает директорию для сохранения графиков."""
    path = get_project_root() / "reports" / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_reports_dir() -> Path:
    """Возвращает директорию reports/."""
    path = get_project_root() / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Настраивает и возвращает логгер проекта.

    Args:
        level: уровень логирования (по умолчанию INFO).

    Returns:
        logging.Logger: настроенный логгер.
    """
    logger = logging.getLogger("predictive_maintenance")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def ensure_file_exists(path: Path, hint: Optional[str] = None) -> None:
    """
    Проверяет наличие файла; при отсутствии выбрасывает FileNotFoundError
    с понятным сообщением.

    Args:
        path: путь к файлу.
        hint: дополнительная подсказка для пользователя.

    Raises:
        FileNotFoundError: если файл не найден.
    """
    if not path.exists():
        message = (
            f"Файл не найден: {path}\n"
            f"Убедитесь, что файл существует по указанному пути."
        )
        if hint:
            message += f"\nПодсказка: {hint}"
        raise FileNotFoundError(message)


def save_artifact(obj: Any, path: Path) -> Path:
    """
    Сохраняет объект (модель, scaler и т.д.) через joblib.

    Args:
        obj: сериализуемый объект.
        path: путь для сохранения.

    Returns:
        Path: путь к сохранённому файлу.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_artifact(path: Path) -> Any:
    """
    Загружает объект, сохранённый через joblib.

    Args:
        path: путь к файлу.

    Returns:
        Any: загруженный объект.

    Raises:
        FileNotFoundError: если файл не найден.
    """
    path = Path(path)
    ensure_file_exists(
        path,
        hint=(
            "Сначала обучите модель (ноутбук notebooks/01_eda_and_modeling.ipynb "
            "или скрипт train_pipeline.py)."
        ),
    )
    return joblib.load(path)


# Константы, связанные с датасетом AI4I 2020
DATASET_FILENAME = "ai4i2020.csv"
TARGET_COLUMN = "Machine failure"
FAILURE_TYPE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLUMNS = ["UDI", "Product ID"]
FEATURE_COLUMNS_RAW = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_FEATURES = [
    "temp_diff",
    "power",
    "wear_intensity",
]

# Чистые имена (без [, ] — XGBoost/LightGBM не принимают такие символы)
COLUMN_RENAME_MAP = {
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
}


def sanitize_feature_names(columns: list) -> list:
    """
    Приводит имена признаков к виду, безопасному для XGBoost/LightGBM.

    Args:
        columns: исходные имена столбцов.

    Returns:
        list: очищенные имена.
    """
    result = []
    for col in columns:
        name = COLUMN_RENAME_MAP.get(str(col), str(col))
        name = (
            name.replace("[", "")
            .replace("]", "")
            .replace("<", "lt")
            .replace(">", "gt")
            .replace(" ", "_")
        )
        result.append(name)
    return result
