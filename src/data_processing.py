"""
Модуль загрузки и предобработки данных AI4I 2020.

Отвечает за:
- загрузку CSV с проверкой наличия файла;
- очистку и удаление ненужных столбцов;
- кодирование категориальных признаков;
- разбиение на train/test со stratify;
- масштабирование числовых признаков.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import (
    COLUMN_RENAME_MAP,
    DATASET_FILENAME,
    FAILURE_TYPE_COLUMNS,
    ID_COLUMNS,
    TARGET_COLUMN,
    ensure_file_exists,
    get_data_path,
    sanitize_feature_names,
    setup_logging,
)

logger = setup_logging()


def load_raw_data(
    path: Optional[Union[str, Path]] = None,
    filename: str = DATASET_FILENAME,
) -> pd.DataFrame:
    """
    Загружает сырой датасет AI4I 2020 Predictive Maintenance.

    Если файл отсутствует — выводит понятное сообщение и поднимает FileNotFoundError.

    Args:
        path: явный путь к CSV (если None — data/ai4i2020.csv).
        filename: имя файла в data/, если path не задан.

    Returns:
        pd.DataFrame: загруженный датасет.

    Raises:
        FileNotFoundError: если CSV не найден.
        ValueError: если файл пуст или нечитаем.
    """
    data_path = Path(path) if path is not None else get_data_path(filename)

    # Проверка наличия файла с понятным сообщением для пользователя
    ensure_file_exists(
        data_path,
        hint=(
            "Скачайте AI4I 2020 Predictive Maintenance Dataset "
            "(UCI ML Repository / Kaggle) и положите файл "
            f"«{DATASET_FILENAME}» в папку data/."
        ),
    )

    try:
        df = pd.read_csv(data_path)
    except Exception as exc:
        raise ValueError(
            f"Не удалось прочитать датасет {data_path}: {exc}"
        ) from exc

    if df.empty:
        raise ValueError(f"Датасет пуст: {data_path}")

    logger.info(
        "Датасет загружен: %s строк, %s столбцов (%s)",
        df.shape[0],
        df.shape[1],
        data_path,
    )
    return df


def get_data_overview(df: pd.DataFrame) -> Dict[str, object]:
    """
    Собирает общую информацию о датасете для EDA.

    Args:
        df: исходный DataFrame.

    Returns:
        dict: shape, dtypes, пропуски, дубликаты, описание числовых полей.
    """
    overview: Dict[str, object] = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "memory_mb": float(df.memory_usage(deep=True).sum() / 1024**2),
    }
    return overview


def print_data_overview(df: pd.DataFrame) -> None:
    """Печатает краткий отчёт по датасету (для ноутбука/CLI)."""
    info = get_data_overview(df)
    print("=" * 60)
    print("ОБЗОР ДАТАСЕТА AI4I 2020")
    print("=" * 60)
    print(f"Размерность: {info['shape'][0]} строк × {info['shape'][1]} столбцов")
    print(f"Память: {info['memory_mb']:.2f} МБ")
    print(f"Пропуски (всего): {info['missing_total']}")
    print(f"Дубликаты: {info['duplicates']}")
    print("\nТипы данных:")
    for col, dtype in info["dtypes"].items():  # type: ignore[union-attr]
        miss = info["missing"][col]  # type: ignore[index]
        print(f"  • {col}: {dtype} (пропусков: {miss})")
    print("=" * 60)


def drop_id_columns(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Удаляет идентификаторы, не несущие предиктивной ценности (UDI, Product ID).

    Args:
        df: исходный DataFrame.
        columns: список столбцов для удаления (по умолчанию ID_COLUMNS).

    Returns:
        pd.DataFrame: копия без ID-столбцов.
    """
    cols = columns or ID_COLUMNS
    existing = [c for c in cols if c in df.columns]
    if existing:
        df = df.drop(columns=existing)
        logger.info("Удалены ID-столбцы: %s", existing)
    return df


def encode_product_type(
    df: pd.DataFrame,
    column: str = "Type",
    encoder: Optional[LabelEncoder] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, LabelEncoder]:
    """
    Кодирует качество продукции Type (L/M/H) в числовой признак.

    В промышленности Type отражает класс изделия (Low / Medium / High quality),
    что влияет на режимы работы оборудования.

    Args:
        df: DataFrame.
        column: имя столбца Type.
        encoder: готовый LabelEncoder (для transform на test).
        fit: если True — обучает новый encoder.

    Returns:
        Tuple[pd.DataFrame, LabelEncoder]: датафрейм с type_encoded и encoder.
    """
    df = df.copy()
    if column not in df.columns:
        logger.warning("Столбец %s отсутствует — кодирование пропущено", column)
        return df, encoder or LabelEncoder()

    if encoder is None:
        encoder = LabelEncoder()

    if fit:
        df["type_encoded"] = encoder.fit_transform(df[column].astype(str))
    else:
        df["type_encoded"] = encoder.transform(df[column].astype(str))

    return df, encoder


def prepare_xy(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    drop_failure_types: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Формирует матрицу признаков X и целевую переменную y.

    Типы отказов (TWF, HDF, ...) по умолчанию удаляются из X,
    т.к. они являются «утечкой» целевой переменной (известны только post-factum).

    Args:
        df: предобработанный DataFrame.
        target: имя целевого столбца.
        drop_failure_types: удалять ли столбцы типов отказов.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: X, y.
    """
    if target not in df.columns:
        raise KeyError(f"Целевая переменная «{target}» не найдена в данных")

    y = df[target].astype(int)
    drop_cols = [target]
    if drop_failure_types:
        drop_cols.extend([c for c in FAILURE_TYPE_COLUMNS if c in df.columns])
    # Сырой Type уже закодирован в type_encoded
    if "Type" in df.columns:
        drop_cols.append("Type")

    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    # Оставляем только числовые признаки
    X = X.select_dtypes(include=[np.number]).copy()
    # Чистые имена столбцов (XGBoost не допускает [, ] в feature_names)
    X.columns = sanitize_feature_names(list(X.columns))
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Разделяет данные на train/test с сохранением баланса классов (stratify).

    В задачах предиктивного обслуживания классы сильно несбалансированы
    (отказы — редкое, но критичное событие), поэтому stratify обязателен.

    Args:
        X: признаки.
        y: целевая переменная.
        test_size: доля тестовой выборки.
        random_state: seed для воспроизводимости.

    Returns:
        X_train, X_test, y_train, y_test.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(
        "Train: %s (отказы: %.2f%%) | Test: %s (отказы: %.2f%%)",
        X_train.shape[0],
        100 * y_train.mean(),
        X_test.shape[0],
        100 * y_test.mean(),
    )
    return X_train, X_test, y_train, y_test


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Масштабирует числовые признаки (StandardScaler: mean=0, std=1).

    Scaler обучается только на train, чтобы исключить утечку данных.

    Args:
        X_train: обучающая выборка.
        X_test: тестовая выборка.
        scaler: готовый scaler (если None — создаётся новый).

    Returns:
        X_train_scaled, X_test_scaled, fitted StandardScaler.
    """
    if scaler is None:
        scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    logger.info("Признаки масштабированы (StandardScaler)")
    return X_train_scaled, X_test_scaled, scaler


def scale_single(
    X: pd.DataFrame,
    scaler: StandardScaler,
) -> pd.DataFrame:
    """
    Применяет уже обученный scaler к новым данным (для инференса).

    Args:
        X: признаки.
        scaler: обученный StandardScaler.

    Returns:
        pd.DataFrame: масштабированные признаки.
    """
    return pd.DataFrame(
        scaler.transform(X),
        columns=X.columns,
        index=X.index,
    )
