"""
Feature Engineering для предиктивного обслуживания (AI4I 2020).

Создаёт промышленно интерпретируемые признаки:
- temp_diff        — разница температур (перегрев процесса);
- power            — мощность (Torque × Rotational speed);
- wear_intensity   — интенсивность износа инструмента.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.utils import setup_logging

logger = setup_logging()


# Имена исходных столбцов (могут слегка отличаться в разных выгрузках)
COL_AIR_TEMP = "Air temperature [K]"
COL_PROCESS_TEMP = "Process temperature [K]"
COL_ROT_SPEED = "Rotational speed [rpm]"
COL_TORQUE = "Torque [Nm]"
COL_TOOL_WEAR = "Tool wear [min]"


def _resolve_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Находит первый существующий столбец из списка кандидатов."""
    for name in candidates:
        if name in df.columns:
            return name
    # Поиск без учёта регистра / пробелов
    normalized = {c.strip().lower(): c for c in df.columns}
    for name in candidates:
        key = name.strip().lower()
        if key in normalized:
            return normalized[key]
    return None


def add_temperature_difference(
    df: pd.DataFrame,
    process_col: Optional[str] = None,
    air_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Создаёт признак temp_diff = Process temperature − Air temperature.

    Физический смысл: чем больше разница, тем выше тепловая нагрузка
    на процесс и риск теплового отказа (HDF — Heat Dissipation Failure).

    Args:
        df: DataFrame с температурами.
        process_col: имя столбца температуры процесса.
        air_col: имя столбца температуры воздуха.

    Returns:
        pd.DataFrame: копия с новым столбцом temp_diff.
    """
    df = df.copy()
    process_col = process_col or _resolve_column(
        df, [COL_PROCESS_TEMP, "Process temperature [K]", "process_temperature"]
    )
    air_col = air_col or _resolve_column(
        df, [COL_AIR_TEMP, "Air temperature [K]", "air_temperature"]
    )

    if process_col is None or air_col is None:
        raise KeyError(
            "Не найдены столбцы температур. "
            f"Ожидались: «{COL_PROCESS_TEMP}» и «{COL_AIR_TEMP}»."
        )

    df["temp_diff"] = df[process_col] - df[air_col]
    return df


def add_power_feature(
    df: pd.DataFrame,
    torque_col: Optional[str] = None,
    speed_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Создаёт признак power = Torque × Rotational speed.

    Физический смысл: пропорциональна механической мощности.
    Высокие значения крутящего момента при высокой скорости —
    индикатор перегрузки и риск PWF (Power Failure).

    Примечание: для физических единиц обычно нужен множитель 2π/60,
    но для ML достаточно относительной шкалы (Torque × rpm).

    Args:
        df: DataFrame.
        torque_col: столбец крутящего момента.
        speed_col: столбец частоты вращения.

    Returns:
        pd.DataFrame: копия с признаком power.
    """
    df = df.copy()
    torque_col = torque_col or _resolve_column(
        df, [COL_TORQUE, "Torque [Nm]", "torque"]
    )
    speed_col = speed_col or _resolve_column(
        df, [COL_ROT_SPEED, "Rotational speed [rpm]", "rotational_speed"]
    )

    if torque_col is None or speed_col is None:
        raise KeyError(
            "Не найдены столбцы Torque / Rotational speed для расчёта мощности."
        )

    df["power"] = df[torque_col] * df[speed_col]
    return df


def add_wear_intensity(
    df: pd.DataFrame,
    wear_col: Optional[str] = None,
    speed_col: Optional[str] = None,
    eps: float = 1e-6,
) -> pd.DataFrame:
    """
    Создаёт признак wear_intensity = Tool wear / Rotational speed.

    Физический смысл: интенсивность износа на единицу оборотов.
    Высокий износ при низкой скорости может указывать на нештатный режим
    и риск TWF (Tool Wear Failure) / OSF (Overstrain Failure).

    Args:
        df: DataFrame.
        wear_col: столбец износа инструмента.
        speed_col: столбец частоты вращения.
        eps: малая константа для защиты от деления на ноль.

    Returns:
        pd.DataFrame: копия с признаком wear_intensity.
    """
    df = df.copy()
    wear_col = wear_col or _resolve_column(
        df, [COL_TOOL_WEAR, "Tool wear [min]", "tool_wear"]
    )
    speed_col = speed_col or _resolve_column(
        df, [COL_ROT_SPEED, "Rotational speed [rpm]", "rotational_speed"]
    )

    if wear_col is None or speed_col is None:
        raise KeyError(
            "Не найдены столбцы Tool wear / Rotational speed "
            "для расчёта интенсивности износа."
        )

    df["wear_intensity"] = df[wear_col] / (df[speed_col] + eps)
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Применяет полный пайплайн feature engineering.

    Создаёт:
        1. temp_diff — разница температур
        2. power — мощность (Torque × Rotational speed)
        3. wear_intensity — интенсивность износа

    Args:
        df: исходный или частично обработанный DataFrame.

    Returns:
        pd.DataFrame: DataFrame с новыми признаками.
    """
    df = add_temperature_difference(df)
    df = add_power_feature(df)
    df = add_wear_intensity(df)
    logger.info(
        "Feature engineering выполнен: temp_diff, power, wear_intensity"
    )
    return df


def get_feature_columns(include_engineered: bool = True) -> List[str]:
    """
    Возвращает список основных признаков для моделирования.

    Args:
        include_engineered: включать ли созданные признаки.

    Returns:
        List[str]: имена признаков.
    """
    base = [
        COL_AIR_TEMP,
        COL_PROCESS_TEMP,
        COL_ROT_SPEED,
        COL_TORQUE,
        COL_TOOL_WEAR,
        "type_encoded",
    ]
    if include_engineered:
        base.extend(["temp_diff", "power", "wear_intensity"])
    return base


def prepare_inference_features(
    air_temp: float,
    process_temp: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    product_type: str = "M",
    type_mapping: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Собирает одну строку признаков для инференса (Streamlit / API).

    Имена столбцов — «чистые» (как после sanitize_feature_names в training).

    Args:
        air_temp: температура воздуха [K].
        process_temp: температура процесса [K].
        rotational_speed: частота вращения [rpm].
        torque: крутящий момент [Nm].
        tool_wear: износ инструмента [min].
        product_type: тип изделия L / M / H.
        type_mapping: словарь кодирования Type (из LabelEncoder.classes_).

    Returns:
        pd.DataFrame: одна строка с признаками (ещё без масштабирования).
    """
    if type_mapping is None:
        # Стандартный порядок LabelEncoder для L, M, H (алфавитный: H, L, M)
        type_mapping = {"H": 0, "L": 1, "M": 2}

    type_encoded = type_mapping.get(str(product_type).upper(), 2)

    # Имена согласованы с sanitize_feature_names / COLUMN_RENAME_MAP
    row = {
        "air_temperature": air_temp,
        "process_temperature": process_temp,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear,
        "type_encoded": type_encoded,
        "temp_diff": process_temp - air_temp,
        "power": torque * rotational_speed,
        "wear_intensity": tool_wear / (rotational_speed + 1e-6),
    }
    return pd.DataFrame([row])
