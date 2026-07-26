"""
Streamlit-дашборд Predictive Maintenance (AI4I 2020).

Вкладки:
1. Обзор проекта — задача, бизнес-ценность, датасет
2. Анализ данных — EDA-графики и распределение отказов
3. Предсказание отказа — интерактивный ввод датчиков
4. Мониторинг модели — метрики, CM, feature importance

Запуск из корня проекта:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Корень проекта в PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_processing import load_raw_data
from src.features import create_features, prepare_inference_features
from src.models import get_feature_importance, load_model_bundle, predict_failure
from src.utils import (
    FAILURE_TYPE_COLUMNS,
    TARGET_COLUMN,
    get_data_path,
    get_figures_dir,
    get_models_dir,
)

# ---------------------------------------------------------------------------
# Конфигурация страницы и стиль
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance | AI4I 2020",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Промышленный тёмный стиль
CUSTOM_CSS = """
<style>
    /* Общий фон и текст */
    .stApp {
        background: linear-gradient(180deg, #0f1419 0%, #1a2332 100%);
    }
    h1, h2, h3 {
        color: #e8eef5 !important;
        font-weight: 600 !important;
    }
    p, li, label, span {
        color: #c5d0dc !important;
    }
    /* Карточки-метрики */
    div[data-testid="stMetric"] {
        background: #1e2a3a;
        border: 1px solid #2d3f54;
        border-radius: 10px;
        padding: 12px 16px;
    }
    div[data-testid="stMetric"] label {
        color: #8fa3b8 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #f0f4f8 !important;
    }
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #0c1118;
        border-right: 1px solid #2d3f54;
    }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        background: #1e2a3a;
        border-radius: 8px 8px 0 0;
        color: #a0b0c0;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: #2a3f55 !important;
        color: #4fc3f7 !important;
    }
    /* Индикаторы риска */
    .risk-box {
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        font-size: 1.15rem;
        font-weight: 600;
        margin: 12px 0;
        border: 1px solid transparent;
    }
    .risk-green {
        background: rgba(46, 204, 113, 0.15);
        border-color: #2ecc71;
        color: #2ecc71 !important;
    }
    .risk-yellow {
        background: rgba(241, 196, 15, 0.15);
        border-color: #f1c40f;
        color: #f1c40f !important;
    }
    .risk-red {
        background: rgba(231, 76, 60, 0.18);
        border-color: #e74c3c;
        color: #e74c3c !important;
    }
    .info-card {
        background: #1e2a3a;
        border: 1px solid #2d3f54;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 12px;
    }
    .footer-note {
        color: #6b7c8f !important;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Кэшированная загрузка данных и модели
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Загрузка датасета...")
def load_dataset() -> Optional[pd.DataFrame]:
    """Загружает AI4I 2020 с обработкой отсутствия файла."""
    try:
        return load_raw_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return None
    except Exception as exc:  # noqa: BLE001
        st.error(f"Ошибка загрузки данных: {exc}")
        return None


@st.cache_resource(show_spinner="Загрузка модели...")
def load_bundle() -> Optional[Dict[str, Any]]:
    """Загружает best_model.joblib."""
    try:
        return load_model_bundle()
    except FileNotFoundError as exc:
        st.warning(str(exc))
        return None
    except Exception as exc:  # noqa: BLE001
        st.error(f"Ошибка загрузки модели: {exc}")
        return None


def risk_level(proba: float) -> Tuple[str, str, str]:
    """
    Определяет уровень риска по вероятности отказа.

    Returns:
        (уровень, css-класс, рекомендация)
    """
    if proba < 0.30:
        return (
            "НИЗКИЙ",
            "risk-green",
            "Оборудование в норме. Плановое обслуживание по графику.",
        )
    if proba < 0.60:
        return (
            "СРЕДНИЙ",
            "risk-yellow",
            "Рекомендуется внеплановая диагностика и усиленный мониторинг.",
        )
    return (
        "ВЫСОКИЙ",
        "risk-red",
        "Высокий риск отказа! Рассмотрите остановку и превентивный ремонт.",
    )


def plotly_dark_layout(fig: go.Figure, title: str = "") -> go.Figure:
    """Применяет тёмную промышленную тему к plotly-графику."""
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e8eef5", size=16)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(30,42,58,0.6)",
        font=dict(color="#c5d0dc"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis=dict(gridcolor="#2d3f54", zerolinecolor="#2d3f54"),
        yaxis=dict(gridcolor="#2d3f54", zerolinecolor="#2d3f54"),
    )
    return fig


# ---------------------------------------------------------------------------
# Вкладки
# ---------------------------------------------------------------------------

def tab_overview(df: Optional[pd.DataFrame]) -> None:
    """Вкладка 1: обзор проекта."""
    st.header("⚙️ Predictive Maintenance — обзор проекта")
    st.markdown(
        """
        <div class="info-card">
        <b>Цель:</b> предсказывать вероятность отказа промышленного оборудования
        по показаниям датчиков и снижать <b>внеплановые простои</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="info-card">
            <h3>🏭 Задача</h3>
            Бинарная классификация:<br>
            <b>Machine failure</b> ∈ {0, 1}<br><br>
            По данным температуры, скорости,
            крутящего момента и износа
            инструмента модель оценивает
            риск отказа в режиме near real-time.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="info-card">
            <h3>💰 Бизнес-ценность</h3>
            • Снижение внеплановых простоев<br>
            • Экономия на аварийном ремонте<br>
            • Планирование запчастей и смен<br>
            • Повышение OEE линии<br>
            • Безопасность персонала
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="info-card">
            <h3>📊 Датасет AI4I 2020</h3>
            Синтетический, но реалистичный<br>
            промышленный датасет (UCI ML).<br><br>
            • 10 000 записей<br>
            • 14 признаков<br>
            • 5 типов отказов (TWF, HDF, PWF, OSF, RNF)
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Типы отказов оборудования")
    fail_desc = pd.DataFrame(
        {
            "Код": ["TWF", "HDF", "PWF", "OSF", "RNF"],
            "Название": [
                "Tool Wear Failure",
                "Heat Dissipation Failure",
                "Power Failure",
                "Overstrain Failure",
                "Random Failure",
            ],
            "Описание": [
                "Отказ из-за критического износа инструмента",
                "Отказ теплоотвода / перегрев процесса",
                "Силовая перегрузка (момент × скорость)",
                "Перенапряжение / чрезмерная нагрузка",
                "Случайный отказ (шум, не связанные причины)",
            ],
        }
    )
    st.dataframe(fail_desc, use_container_width=True, hide_index=True)

    if df is not None:
        st.subheader("Ключевые показатели датасета")
        c1, c2, c3, c4 = st.columns(4)
        n_fail = int(df[TARGET_COLUMN].sum()) if TARGET_COLUMN in df.columns else 0
        rate = 100 * n_fail / len(df) if len(df) else 0
        c1.metric("Записей", f"{len(df):,}")
        c2.metric("Признаков", f"{df.shape[1]}")
        c3.metric("Отказов", f"{n_fail:,}")
        c4.metric("Доля отказов", f"{rate:.2f}%")


def tab_eda(df: Optional[pd.DataFrame]) -> None:
    """Вкладка 2: анализ данных."""
    st.header("📈 Анализ данных (EDA)")

    if df is None:
        st.warning(
            f"Датасет не загружен. Положите файл `{get_data_path().name}` "
            f"в папку `data/`."
        )
        return

    df_plot = df.copy()
    df_plot["Статус"] = df_plot[TARGET_COLUMN].map({0: "Норма", 1: "Отказ"})

    # Распределение целевой
    st.subheader("Распределение Machine failure")
    col_a, col_b = st.columns([1, 1])
    with col_a:
        counts = df_plot["Статус"].value_counts().reset_index()
        counts.columns = ["Статус", "Количество"]
        fig = px.pie(
            counts,
            names="Статус",
            values="Количество",
            color="Статус",
            color_discrete_map={"Норма": "#2ecc71", "Отказ": "#e74c3c"},
            hole=0.45,
        )
        plotly_dark_layout(fig, "Доля отказов vs норма")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        fail_counts = {
            col: int(df[col].sum())
            for col in FAILURE_TYPE_COLUMNS
            if col in df.columns
        }
        fail_df = pd.DataFrame(
            {"Тип отказа": list(fail_counts.keys()), "Количество": list(fail_counts.values())}
        )
        fig2 = px.bar(
            fail_df,
            x="Тип отказа",
            y="Количество",
            color="Количество",
            color_continuous_scale="Reds",
        )
        plotly_dark_layout(fig2, "Распределение типов отказов")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown(
        """
        <div class="info-card">
        <b>Вывод:</b> отказы редки (~3%), классы сильно несбалансированы.
        В промышленности это типично: модель должна максимизировать
        <b>Recall</b> (не пропускать отказы), даже ценой ложных тревог.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Распределения ключевых признаков
    st.subheader("Ключевые датчики: распределение")
    sensor_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    available = [c for c in sensor_cols if c in df_plot.columns]
    selected = st.multiselect(
        "Выберите признаки",
        available,
        default=available[:3] if available else [],
    )

    if selected:
        for col in selected:
            fig = px.histogram(
                df_plot,
                x=col,
                color="Статус",
                barmode="overlay",
                opacity=0.7,
                color_discrete_map={"Норма": "#3498db", "Отказ": "#e74c3c"},
                nbins=40,
            )
            plotly_dark_layout(fig, f"Распределение: {col}")
            st.plotly_chart(fig, use_container_width=True)

    # Boxplot
    st.subheader("Boxplot: признаки в разрезе отказа")
    box_col = st.selectbox("Признак для boxplot", available, index=min(3, len(available) - 1) if available else 0)
    if box_col:
        fig_box = px.box(
            df_plot,
            x="Статус",
            y=box_col,
            color="Статус",
            color_discrete_map={"Норма": "#2ecc71", "Отказ": "#e74c3c"},
            points="outliers",
        )
        plotly_dark_layout(fig_box, f"Boxplot — {box_col}")
        st.plotly_chart(fig_box, use_container_width=True)

    # Корреляции
    st.subheader("Корреляционная матрица")
    num_df = df.select_dtypes(include=[np.number])
    # Убираем ID-подобные столбцы
    drop_like = [c for c in num_df.columns if c in ("UDI",)]
    num_df = num_df.drop(columns=drop_like, errors="ignore")
    corr = num_df.corr()
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    plotly_dark_layout(fig_corr, "Корреляции признаков")
    fig_corr.update_layout(height=560)
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown(
        """
        <div class="info-card">
        <b>Вывод:</b> Process temperature коррелирует с Air temperature;
        Torque и Rotational speed связаны обратной зависимостью
        (физическая природа мощности). Износ (Tool wear) и момент —
        ключевые драйверы отказов TWF / OSF / PWF.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Статические графики из pipeline (если есть)
    figures_dir = get_figures_dir()
    static_imgs = [
        ("target_distribution.png", "Распределение целевой (из pipeline)"),
        ("model_comparison.png", "Сравнение моделей"),
        ("feature_importance.png", "Feature Importance"),
    ]
    existing = [(p, t) for p, t in static_imgs if (figures_dir / p).exists()]
    if existing:
        st.subheader("Графики из pipeline обучения")
        for fname, title in existing:
            st.caption(title)
            st.image(str(figures_dir / fname), use_container_width=True)


def tab_prediction(bundle: Optional[Dict[str, Any]]) -> None:
    """Вкладка 3: предсказание отказа."""
    st.header("🔮 Предсказание отказа оборудования")

    if bundle is None:
        st.error(
            "Модель не найдена. Обучите её командой:\n\n"
            "`python train_pipeline.py`\n\n"
            f"Ожидаемый файл: `{get_models_dir() / 'best_model.joblib'}`"
        )
        return

    st.markdown(
        f"""
        <div class="info-card">
        Активная модель: <b>{bundle.get('model_name', 'N/A')}</b><br>
        Введите показания датчиков — система оценит вероятность отказа
        и уровень риска для производственной линии.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Показания датчиков")
        product_type = st.selectbox(
            "Тип изделия (качество)",
            options=["L", "M", "H"],
            index=1,
            help="L — Low, M — Medium, H — High quality",
        )
        air_temp = st.slider(
            "Air temperature [K]",
            min_value=295.0,
            max_value=305.0,
            value=300.0,
            step=0.1,
        )
        process_temp = st.slider(
            "Process temperature [K]",
            min_value=305.0,
            max_value=314.0,
            value=310.0,
            step=0.1,
        )
        rot_speed = st.slider(
            "Rotational speed [rpm]",
            min_value=1168,
            max_value=2886,
            value=1500,
            step=1,
        )
        torque = st.slider(
            "Torque [Nm]",
            min_value=3.8,
            max_value=76.6,
            value=40.0,
            step=0.1,
        )
        tool_wear = st.slider(
            "Tool wear [min]",
            min_value=0,
            max_value=253,
            value=100,
            step=1,
        )

    type_mapping = bundle.get("type_mapping") or {"H": 0, "L": 1, "M": 2}

    X_inf = prepare_inference_features(
        air_temp=air_temp,
        process_temp=process_temp,
        rotational_speed=float(rot_speed),
        torque=torque,
        tool_wear=float(tool_wear),
        product_type=product_type,
        type_mapping=type_mapping,
    )

    # Выравниваем признаки под модель
    feature_names = bundle["feature_names"]
    for col in feature_names:
        if col not in X_inf.columns:
            X_inf[col] = 0.0
    X_inf = X_inf[feature_names]

    try:
        y_pred, y_proba = predict_failure(bundle, X_inf)
        proba = float(y_proba[0])
        pred = int(y_pred[0])
    except Exception as exc:  # noqa: BLE001
        st.error(f"Ошибка предсказания: {exc}")
        return

    level, css, advice = risk_level(proba)

    with col_right:
        st.subheader("Результат диагностики")
        st.metric("Вероятность отказа", f"{proba * 100:.1f}%")
        label = "ОТКАЗ" if pred == 1 else "НОРМА"
        st.markdown(
            f'<div class="risk-box {css}">'
            f"Класс: {label}<br>Уровень риска: {level}<br>"
            f"<span style='font-size:0.95rem;font-weight:400'>{advice}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Gauge
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                number={"suffix": "%", "font": {"color": "#e8eef5"}},
                title={"text": "Риск отказа", "font": {"color": "#c5d0dc"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8fa3b8"},
                    "bar": {"color": "#4fc3f7"},
                    "bgcolor": "#1e2a3a",
                    "bordercolor": "#2d3f54",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(46,204,113,0.35)"},
                        {"range": [30, 60], "color": "rgba(241,196,15,0.35)"},
                        {"range": [60, 100], "color": "rgba(231,76,60,0.35)"},
                    ],
                    "threshold": {
                        "line": {"color": "#fff", "width": 2},
                        "thickness": 0.8,
                        "value": proba * 100,
                    },
                },
            )
        )
        fig_g.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#c5d0dc"},
            height=280,
            margin=dict(l=20, r=20, t=40, b=10),
        )
        st.plotly_chart(fig_g, use_container_width=True)

        # Инженерные признаки
        st.caption("Рассчитанные инженерные признаки")
        eng = pd.DataFrame(
            {
                "Признак": ["temp_diff [K]", "power (T×n)", "wear_intensity"],
                "Значение": [
                    f"{process_temp - air_temp:.2f}",
                    f"{torque * rot_speed:.1f}",
                    f"{tool_wear / (rot_speed + 1e-6):.5f}",
                ],
            }
        )
        st.dataframe(eng, hide_index=True, use_container_width=True)

    # Feature importance (глобальная) — подсказка, что влияет сильнее
    st.subheader("Какие признаки сильнее влияют на модель")
    try:
        imp = get_feature_importance(bundle["model"], feature_names)
        fig_imp = px.bar(
            imp,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Tealgrn",
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        plotly_dark_layout(fig_imp, "Глобальная важность признаков")
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption(
            "Показана глобальная feature importance модели. "
            "Для локальных объяснений (SHAP) см. раздел «Возможные улучшения» в README."
        )
    except Exception:  # noqa: BLE001
        st.info("Feature importance недоступна для текущей модели.")


def tab_monitoring(bundle: Optional[Dict[str, Any]]) -> None:
    """Вкладка 4: мониторинг модели."""
    st.header("📡 Мониторинг модели")

    if bundle is None:
        st.warning("Модель не загружена — метрики недоступны.")
        # Попробуем metrics.json
        metrics_path = get_models_dir() / "metrics.json"
        if metrics_path.exists():
            import json

            with open(metrics_path, encoding="utf-8") as f:
                data = json.load(f)
            st.subheader("Метрики из metrics.json")
            st.json(data)
        return

    metrics = bundle.get("metrics") or {}
    model_name = bundle.get("model_name", "N/A")

    st.markdown(
        f"""
        <div class="info-card">
        Лучшая модель: <b>{model_name}</b><br>
        Критерий выбора: <b>Recall → F1 → ROC-AUC</b>
        (пропуск отказа в промышленности дороже ложной тревоги).
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
    c2.metric("Precision", f"{metrics.get('precision', 0):.4f}")
    c3.metric("Recall", f"{metrics.get('recall', 0):.4f}")
    c4.metric("F1-score", f"{metrics.get('f1', 0):.4f}")
    c5.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}")

    # Confusion matrix
    st.subheader("Confusion Matrix")
    cm = metrics.get("confusion_matrix")
    if cm is not None:
        cm_arr = np.array(cm)
        fig_cm = px.imshow(
            cm_arr,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Предсказано", y="Факт", color="N"),
            x=["Норма", "Отказ"],
            y=["Норма", "Отказ"],
            aspect="equal",
        )
        plotly_dark_layout(fig_cm, f"Confusion Matrix — {model_name}")
        st.plotly_chart(fig_cm, use_container_width=True)

        tn, fp, fn, tp = cm_arr.ravel() if cm_arr.size == 4 else (0, 0, 0, 0)
        st.markdown(
            f"""
            <div class="info-card">
            TN={tn} &nbsp;|&nbsp; FP={fp} &nbsp;|&nbsp; FN={fn} &nbsp;|&nbsp; TP={tp}<br>
            <b>FN (пропущенные отказы)</b> — самый дорогой тип ошибки на производстве.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Confusion matrix отсутствует в бандле модели.")

    # Feature importance
    st.subheader("Feature Importance")
    try:
        imp = get_feature_importance(
            bundle["model"], bundle.get("feature_names", [])
        )
        fig_imp = px.bar(
            imp,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Viridis",
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        plotly_dark_layout(fig_imp, f"Feature Importance — {model_name}")
        st.plotly_chart(fig_imp, use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.info(f"Не удалось построить feature importance: {exc}")

    # Сравнение моделей из metrics.json
    metrics_path = get_models_dir() / "metrics.json"
    if metrics_path.exists():
        import json

        with open(metrics_path, encoding="utf-8") as f:
            data = json.load(f)
        comparison = data.get("comparison")
        if comparison:
            st.subheader("Сравнение всех моделей")
            comp_df = pd.DataFrame(comparison)
            st.dataframe(
                comp_df.style.format(
                    {
                        "Accuracy": "{:.4f}",
                        "Precision": "{:.4f}",
                        "Recall": "{:.4f}",
                        "F1-score": "{:.4f}",
                        "ROC-AUC": "{:.4f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            melted = comp_df.melt(
                id_vars="Model",
                value_vars=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
                var_name="Metric",
                value_name="Value",
            )
            fig_cmp = px.bar(
                melted,
                x="Model",
                y="Value",
                color="Metric",
                barmode="group",
            )
            plotly_dark_layout(fig_cmp, "Сравнение метрик моделей")
            st.plotly_chart(fig_cmp, use_container_width=True)

    # Статические изображения
    figures_dir = get_figures_dir()
    for fname, title in [
        ("confusion_matrix.png", "Confusion Matrix (pipeline)"),
        ("feature_importance.png", "Feature Importance (pipeline)"),
        ("model_comparison.png", "Сравнение моделей (pipeline)"),
    ]:
        path = figures_dir / fname
        if path.exists():
            with st.expander(title):
                st.image(str(path), use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Точка входа Streamlit-приложения."""
    st.sidebar.title("⚙️ PdM Control")
    st.sidebar.markdown(
        "Система предиктивного обслуживания оборудования\n\n"
        "**Датасет:** AI4I 2020  \n"
        "**Стек:** scikit-learn · XGBoost · Streamlit"
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Корень проекта:\n`{ROOT}`")
    data_ok = get_data_path().exists()
    model_ok = (get_models_dir() / "best_model.joblib").exists()
    st.sidebar.markdown(
        f"Данные: {'✅' if data_ok else '❌'}  \n"
        f"Модель: {'✅' if model_ok else '❌'}"
    )

    df = load_dataset() if data_ok else None
    bundle = load_bundle() if model_ok else None

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📋 Обзор проекта",
            "📈 Анализ данных",
            "🔮 Предсказание отказа",
            "📡 Мониторинг модели",
        ]
    )

    with tab1:
        tab_overview(df)
    with tab2:
        tab_eda(df)
    with tab3:
        tab_prediction(bundle)
    with tab4:
        tab_monitoring(bundle)

    st.markdown(
        '<p class="footer-note">Predictive Maintenance · AI4I 2020 · '
        "Портфолио-проект · Цифровые технологии в промышленности</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
