"""
Обучение, оценка и сохранение моделей предиктивного обслуживания.

Модели (минимум 4):
- Logistic Regression
- Random Forest
- Gradient Boosting (sklearn)
- XGBoost (или LightGBM / HistGradientBoosting как fallback)

Критерий выбора лучшей модели: приоритет Recall (пропуск отказа дороже),
затем F1-score и ROC-AUC.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.utils import get_models_dir, setup_logging

logger = setup_logging()

# XGBoost может отсутствовать или не загружаться (например, нет libomp на macOS)
XGBOOST_AVAILABLE = False
XGBClassifier = None  # type: ignore
try:
    from xgboost import XGBClassifier as _XGBClassifier

    XGBClassifier = _XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception as exc:  # pragma: no cover  # noqa: BLE001
    logger.warning("XGBoost недоступен (%s) — пробуем LightGBM", exc)

# LightGBM — запасной бустинг, если XGBoost недоступен
LIGHTGBM_AVAILABLE = False
LGBMClassifier = None  # type: ignore
try:
    from lightgbm import LGBMClassifier as _LGBMClassifier

    LGBMClassifier = _LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except Exception:  # pragma: no cover  # noqa: BLE001
    if not XGBOOST_AVAILABLE:
        logger.warning(
            "LightGBM также недоступен. "
            "Будут обучены только LR, RF и sklearn GradientBoosting."
        )


def get_model_zoo(random_state: int = 42) -> Dict[str, Any]:
    """
    Возвращает словарь моделей для сравнения.

    Args:
        random_state: seed для воспроизводимости.

    Returns:
        Dict[str, estimator]: имя → неинициализированная/инициализированная модель.
    """
    models: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
            solver="lbfgs",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=4,
            random_state=random_state,
        ),
    }

    # 4-я модель: XGBoost → LightGBM → HistGradientBoosting (всегда доступен в sklearn)
    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
            # scale_pos_weight задаётся динамически при обучении
        )
    elif LIGHTGBM_AVAILABLE and LGBMClassifier is not None:
        # Запасной вариант, если XGBoost не удалось загрузить (часто macOS + OpenMP)
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        # Чистый sklearn-бустинг (без OpenMP) — гарантирует 4-ю модель
        models["Hist Gradient Boosting"] = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_depth=5,
            class_weight="balanced",
            random_state=random_state,
        )
        logger.info(
            "Используется HistGradientBoosting (sklearn) вместо XGBoost/LightGBM. "
            "Для XGBoost на macOS: brew install libomp"
        )
    return models


def evaluate_classifier(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Считает полный набор метрик для классификатора.

    Args:
        model: обученная модель (с predict / predict_proba).
        X_test: тестовые признаки.
        y_test: истинные метки.
        threshold: порог вероятности для класса «отказ».

    Returns:
        dict с accuracy, precision, recall, f1, roc_auc, confusion_matrix,
        y_pred, y_proba, fpr, tpr.
    """
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        # fallback для моделей без вероятностей
        y_proba = model.decision_function(X_test)
        y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min() + 1e-9)

    y_pred = (y_proba >= threshold).astype(int)

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    metrics["fpr"] = fpr
    metrics["tpr"] = tpr
    return metrics


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    Обучает все модели из zoo и сравнивает метрики.

    Для XGBoost автоматически выставляется scale_pos_weight
    для учёта дисбаланса классов.

    Args:
        X_train, X_test, y_train, y_test: выборки.
        random_state: seed.

    Returns:
        trained_models: dict имя → обученная модель
        comparison_df: таблица метрик
        all_metrics: dict имя → полный dict метрик
    """
    zoo = get_model_zoo(random_state=random_state)
    trained: Dict[str, Any] = {}
    all_metrics: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []

    # Дисбаланс: отношение «норма / отказ»
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    pos_weight = n_neg / max(n_pos, 1)

    for name, model in zoo.items():
        logger.info("Обучение модели: %s ...", name)

        # Настройка XGBoost / LightGBM под дисбаланс классов
        if name == "XGBoost" and hasattr(model, "set_params"):
            model.set_params(scale_pos_weight=pos_weight)
        if name == "LightGBM" and hasattr(model, "set_params"):
            # class_weight=balanced уже задан; scale_pos_weight — доп. опция
            model.set_params(scale_pos_weight=pos_weight)

        model.fit(X_train, y_train)
        metrics = evaluate_classifier(model, X_test, y_test)

        trained[name] = model
        all_metrics[name] = metrics
        rows.append(
            {
                "Model": name,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-score": metrics["f1"],
                "ROC-AUC": metrics["roc_auc"],
            }
        )
        logger.info(
            "  %s → F1=%.4f | Recall=%.4f | ROC-AUC=%.4f",
            name,
            metrics["f1"],
            metrics["recall"],
            metrics["roc_auc"],
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["Recall", "F1-score", "ROC-AUC"],
        ascending=False,
    ).reset_index(drop=True)

    return trained, comparison_df, all_metrics


def select_best_model(
    comparison_df: pd.DataFrame,
    trained_models: Dict[str, Any],
    all_metrics: Dict[str, Dict[str, Any]],
) -> Tuple[str, Any, Dict[str, Any]]:
    """
    Выбирает лучшую модель с приоритетом на Recall (пропуск отказа критичен),
    затем F1-score и ROC-AUC.

    Args:
        comparison_df: таблица метрик.
        trained_models: обученные модели.
        all_metrics: полные метрики.

    Returns:
        best_name, best_model, best_metrics.
    """
    # comparison_df уже отсортирован по Recall → F1 → ROC-AUC
    best_name = str(comparison_df.iloc[0]["Model"])
    best_model = trained_models[best_name]
    best_metrics = all_metrics[best_name]
    logger.info(
        "Лучшая модель: %s (Recall=%.4f, F1=%.4f, ROC-AUC=%.4f)",
        best_name,
        best_metrics["recall"],
        best_metrics["f1"],
        best_metrics["roc_auc"],
    )
    return best_name, best_model, best_metrics


def get_feature_importance(
    model: Any,
    feature_names: List[str],
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """
    Извлекает важность признаков (feature_importances_ или |coef_|).

    Args:
        model: обученная модель.
        feature_names: имена признаков.
        top_n: сколько топ-признаков вернуть (None — все).

    Returns:
        pd.DataFrame: Feature, Importance (отсортировано по убыванию).
    """
    # Pipeline: берём последний шаг
    est = model
    if isinstance(model, Pipeline):
        est = model.steps[-1][1]

    if hasattr(est, "feature_importances_"):
        importances = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        importances = np.abs(np.asarray(est.coef_).ravel())
    else:
        raise AttributeError(
            f"Модель {type(est).__name__} не поддерживает feature importance"
        )

    df_imp = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=False)

    if top_n is not None:
        df_imp = df_imp.head(top_n)
    return df_imp.reset_index(drop=True)


def save_model_bundle(
    model: Any,
    scaler: Any,
    feature_names: List[str],
    metrics: Dict[str, Any],
    model_name: str,
    label_encoder: Any = None,
    path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Сохраняет полный бандл для инференса: модель + scaler + метаданные.

    Args:
        model: лучшая модель.
        scaler: StandardScaler.
        feature_names: порядок признаков.
        metrics: метрики на тесте.
        model_name: человекочитаемое имя.
        label_encoder: LabelEncoder для Type (опционально).
        path: путь сохранения (по умолчанию models/best_model.joblib).

    Returns:
        Path: путь к сохранённому файлу.
    """
    if path is None:
        path = get_models_dir() / "best_model.joblib"
    else:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    # Убираем массивы numpy из метрик для чистой сериализации
    clean_metrics = {
        k: v
        for k, v in metrics.items()
        if k not in ("y_pred", "y_proba", "fpr", "tpr")
    }

    type_mapping: Optional[Dict[str, int]] = None
    if label_encoder is not None and hasattr(label_encoder, "classes_"):
        type_mapping = {
            str(cls): int(idx)
            for idx, cls in enumerate(label_encoder.classes_)
        }

    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_names": list(feature_names),
        "metrics": clean_metrics,
        "model_name": model_name,
        "label_encoder": label_encoder,
        "type_mapping": type_mapping,
    }
    joblib.dump(bundle, path)
    logger.info("Модель сохранена: %s", path)
    return path


def load_model_bundle(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Загружает бандл модели для инференса.

    Args:
        path: путь к .joblib (по умолчанию models/best_model.joblib).

    Returns:
        dict с ключами model, scaler, feature_names, metrics, model_name, ...
    """
    if path is None:
        path = get_models_dir() / "best_model.joblib"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {path}\n"
            "Обучите модель в notebooks/01_eda_and_modeling.ipynb "
            "или запустите python train_pipeline.py"
        )
    bundle = joblib.load(path)
    logger.info("Модель загружена: %s (%s)", path, bundle.get("model_name"))
    return bundle


def predict_failure(
    bundle: Dict[str, Any],
    X: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Предсказывает класс и вероятность отказа.

    Args:
        bundle: загруженный model bundle.
        X: признаки (ещё без масштабирования, в исходном порядке столбцов).

    Returns:
        (y_pred, y_proba) — массивы формы (n_samples,).
    """
    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_names = bundle["feature_names"]

    # Выравниваем порядок столбцов
    missing = [c for c in feature_names if c not in X.columns]
    if missing:
        raise ValueError(f"Отсутствуют признаки: {missing}")

    X_ordered = X[feature_names]
    X_scaled = pd.DataFrame(
        scaler.transform(X_ordered),
        columns=feature_names,
        index=X_ordered.index,
    )
    proba = model.predict_proba(X_scaled)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return pred, proba
