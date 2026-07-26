"""
Скрипт полного пайплайна обучения Predictive Maintenance.

Использование:
    python train_pipeline.py

Что делает:
1. Загружает data/ai4i2020.csv
2. Feature engineering + предобработка
3. Обучает 4 модели и выбирает лучшую (приоритет Recall)
4. Сохраняет models/best_model.joblib и models/metrics.json
5. Сохраняет ключевые графики в reports/figures/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Добавляем корень проекта в PYTHONPATH
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_processing import (
    drop_id_columns,
    encode_product_type,
    load_raw_data,
    prepare_xy,
    print_data_overview,
    scale_features,
    split_data,
)
from src.features import create_features
from src.models import (
    get_feature_importance,
    save_model_bundle,
    select_best_model,
    train_and_evaluate_models,
)
from src.utils import get_figures_dir, get_models_dir, get_reports_dir, setup_logging

logger = setup_logging()


def plot_and_save_comparison(comparison_df: pd.DataFrame, figures_dir: Path) -> None:
    """Сохраняет сравнительный barplot метрик моделей."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    melted = comparison_df.melt(
        id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Value"
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="Model", y="Value", hue="Metric", ax=ax, palette="viridis")
    ax.set_title("Сравнение моделей предиктивного обслуживания", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    path = figures_dir / "model_comparison.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("График сравнения моделей: %s", path)


def plot_confusion_matrix(cm: list, model_name: str, figures_dir: Path) -> None:
    """Сохраняет confusion matrix лучшей модели."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Норма", "Отказ"],
        yticklabels=["Норма", "Отказ"],
        ax=ax,
    )
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Факт")
    ax.set_title(f"Confusion Matrix — {model_name}", fontweight="bold")
    plt.tight_layout()
    path = figures_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix: %s", path)


def plot_feature_importance(imp_df: pd.DataFrame, model_name: str, figures_dir: Path) -> None:
    """Сохраняет barplot feature importance."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=imp_df,
        y="Feature",
        x="Importance",
        ax=ax,
        palette="mako",
        hue="Feature",
        legend=False,
    )
    ax.set_title(f"Feature Importance — {model_name}", fontweight="bold")
    ax.set_xlabel("Важность")
    ax.set_ylabel("")
    plt.tight_layout()
    path = figures_dir / "feature_importance.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Feature importance: %s", path)


def main() -> None:
    """Точка входа пайплайна обучения."""
    print("\n" + "=" * 60)
    print("  PREDICTIVE MAINTENANCE — пайплайн обучения")
    print("  Датасет: AI4I 2020")
    print("=" * 60 + "\n")

    figures_dir = get_figures_dir()
    models_dir = get_models_dir()
    reports_dir = get_reports_dir()

    # 1. Загрузка
    try:
        df = load_raw_data()
    except FileNotFoundError as exc:
        print(f"\n❌ {exc}\n")
        sys.exit(1)

    print_data_overview(df)

    # 2. Предобработка + FE
    df = drop_id_columns(df)
    df = create_features(df)
    df, label_encoder = encode_product_type(df, fit=True)

    X, y = prepare_xy(df, drop_failure_types=True)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    # 3. Моделирование
    trained, comparison_df, all_metrics = train_and_evaluate_models(
        X_train_s, X_test_s, y_train, y_test
    )
    print("\nСравнительная таблица метрик:")
    print(comparison_df.to_string(index=False))

    best_name, best_model, best_metrics = select_best_model(
        comparison_df, trained, all_metrics
    )

    # 4. Сохранение модели
    bundle_path = save_model_bundle(
        model=best_model,
        scaler=scaler,
        feature_names=list(X.columns),
        metrics=best_metrics,
        model_name=best_name,
        label_encoder=label_encoder,
        path=models_dir / "best_model.joblib",
    )

    # 5. Метрики в JSON
    metrics_export = {
        "best_model": best_name,
        "comparison": comparison_df.to_dict(orient="records"),
        "best_metrics": {
            k: v
            for k, v in best_metrics.items()
            if k not in ("y_pred", "y_proba", "fpr", "tpr")
        },
        "feature_names": list(X.columns),
    }
    metrics_path = models_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, ensure_ascii=False, indent=2)
    logger.info("Метрики сохранены: %s", metrics_path)

    # Также в reports/
    with open(reports_dir / "metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, ensure_ascii=False, indent=2)

    # 6. Графики
    plot_and_save_comparison(comparison_df, figures_dir)
    plot_confusion_matrix(best_metrics["confusion_matrix"], best_name, figures_dir)

    try:
        imp = get_feature_importance(best_model, list(X.columns))
        plot_feature_importance(imp, best_name, figures_dir)
        imp.to_csv(reports_dir / "feature_importance.csv", index=False)
    except AttributeError as exc:
        logger.warning("Feature importance недоступна: %s", exc)

    # EDA: распределение целевой
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = y.value_counts().sort_index()
    ax.bar(["Норма (0)", "Отказ (1)"], counts.values, color=["#2ecc71", "#e74c3c"])
    ax.set_title("Распределение Machine failure", fontweight="bold")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 50, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    fig.savefig(figures_dir / "target_distribution.png", dpi=120)
    plt.close(fig)

    print("\n" + "=" * 60)
    print(f"✅ Лучшая модель: {best_name}")
    print(f"   Recall  = {best_metrics['recall']:.4f}")
    print(f"   F1      = {best_metrics['f1']:.4f}")
    print(f"   ROC-AUC = {best_metrics['roc_auc']:.4f}")
    print(f"   Сохранена: {bundle_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
