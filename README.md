# ⚙️ Predictive Maintenance — AI4I 2020

Портфолио-проект по **предиктивному обслуживанию промышленного оборудования** на датасете **AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository).

Модель оценивает **вероятность отказа** по показаниям датчиков (температура, скорость, момент, износ инструмента) и помогает снижать **внеплановые простои** на производстве.

> Трек: *Цифровые технологии в промышленности* · уровень: portfolio-ready student project

---

## 🎯 Цель проекта

Решить прикладную промышленную задачу:

> По оперативным данным датчиков предсказать риск отказа оборудования **до** аварийной остановки, чтобы планировать ремонт, запчасти и смены.

Целевая переменная: **`Machine failure`** ∈ {0 — норма, 1 — отказ}.

---

## 💰 Бизнес-ценность

| Эффект | Описание |
|--------|----------|
| Снижение простоев | Переход от реактивного ремонта к предиктивному |
| Экономия на ремонте | Превентивная замена узлов дешевле аварийной |
| OEE | Рост Overall Equipment Effectiveness линии |
| Безопасность | Меньше внештатных сценариев для персонала |
| Планирование | Прогноз нагрузки на сервисную службу и склад ЗИП |

В промышленности **пропуск отказа (False Negative)** обычно дороже ложной тревоги (False Positive). Поэтому при выборе модели приоритет: **Recall → F1-score → ROC-AUC**.

---

## 📊 Датасет

**AI4I 2020 Predictive Maintenance Dataset** — синтетический, но реалистичный промышленный набор:

- **10 000** наблюдений, **14** признаков  
- Источник: [UCI ML Repository — AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)  
- Файл: `data/ai4i2020.csv`

### Признаки

| Столбец | Описание |
|---------|----------|
| UDI / Product ID | Идентификаторы (не используются в модели) |
| Type | Качество изделия: L / M / H |
| Air temperature [K] | Температура воздуха |
| Process temperature [K] | Температура процесса |
| Rotational speed [rpm] | Частота вращения |
| Torque [Nm] | Крутящий момент |
| Tool wear [min] | Износ инструмента |
| Machine failure | **Целевая** (0/1) |
| TWF, HDF, PWF, OSF, RNF | Типы отказа (post-factum, не в X) |

### Типы отказов

| Код | Название | Суть |
|-----|----------|------|
| TWF | Tool Wear Failure | Критический износ инструмента |
| HDF | Heat Dissipation Failure | Проблемы теплоотвода / перегрев |
| PWF | Power Failure | Силовая перегрузка |
| OSF | Overstrain Failure | Перенапряжение |
| RNF | Random Failure | Случайный отказ |

Положите CSV в `data/ai4i2020.csv`. Если файла нет, код выведет понятное сообщение.

---

## 📁 Структура проекта

```text
Predictive Maintenance/
├── data/
│   └── ai4i2020.csv                  # датасет (пользователь кладёт сюда)
├── notebooks/
│   └── 01_eda_and_modeling.ipynb     # полный EDA + обучение моделей
├── src/
│   ├── __init__.py
│   ├── data_processing.py            # загрузка, split, scaling
│   ├── features.py                   # feature engineering
│   ├── models.py                     # обучение, метрики, save/load
│   └── utils.py                      # пути, логирование, константы
├── app/
│   └── streamlit_app.py              # интерактивный дашборд
├── models/                           # best_model.joblib, metrics.json
├── reports/
│   └── figures/                      # графики EDA и моделей
├── train_pipeline.py                 # CLI-пайплайн обучения
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Установка и запуск

### 1. Клонирование / переход в папку

```bash
cd "Predictive Maintenance"
```

### 2. Виртуальное окружение (рекомендуется)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**macOS + XGBoost/LightGBM:** если возникает ошибка `libomp.dylib`, установите OpenMP:

```bash
brew install libomp
```

Если XGBoost всё же недоступен, пайплайн автоматически подставит **LightGBM** или **HistGradientBoosting** (sklearn) — всегда будет ≥ 4 моделей.

### 3. Датасет

Скачайте **AI4I 2020** и сохраните как:

```text
data/ai4i2020.csv
```

(В репозитории файл уже может быть, если вы его добавили.)

### 4. Обучение моделей

**Вариант A — скрипт:**

```bash
python train_pipeline.py
```

**Вариант B — ноутбук:**

```bash
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

После обучения появятся:

- `models/best_model.joblib` — модель + scaler + метаданные  
- `models/metrics.json` — метрики сравнения  
- `reports/figures/*.png` — графики  

### 5. Streamlit-дашборд

```bash
streamlit run app/streamlit_app.py
```

Откроется интерфейс с вкладками:

1. **Обзор проекта** — задача, бизнес-ценность, датасет  
2. **Анализ данных** — EDA, распределение отказов, корреляции  
3. **Предсказание отказа** — ввод датчиков → вероятность, класс, риск  
4. **Мониторинг модели** — метрики, confusion matrix, feature importance  

---

## 🧠 Методология

### Feature Engineering (обязательные признаки)

| Признак | Формула | Промышленный смысл |
|---------|---------|-------------------|
| `temp_diff` | Process temp − Air temp | Тепловая нагрузка, риск HDF |
| `power` | Torque × Rotational speed | Механическая мощность, риск PWF |
| `wear_intensity` | Tool wear / Rotational speed | Интенсивность износа, риск TWF/OSF |

### Модели

1. **Logistic Regression** (balanced) — интерпретируемый baseline  
2. **Random Forest** (class_weight=balanced)  
3. **XGBoost** (scale_pos_weight)  
4. **Gradient Boosting** (sklearn)  

### Метрики

- Accuracy, Precision, Recall, F1-score  
- ROC-AUC  
- Confusion Matrix  
- Feature Importance (RF / XGBoost / лучшая модель)  

**Выбор лучшей модели:** сортировка по **Recall → F1 → ROC-AUC**.

---

## 📈 Результаты моделей

Метрики на hold-out **20%** (stratify, `random_state=42`) после `python train_pipeline.py`:

| Модель | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|--------|----------|-----------|--------|----------|---------|
| **Random Forest** ⭐ | **0.984** | 0.725 | **0.853** | 0.784 | **0.984** |
| Logistic Regression | 0.860 | 0.177 | **0.853** | 0.293 | 0.935 |
| XGBoost | 0.986 | 0.770 | 0.838 | 0.803 | 0.979 |
| Gradient Boosting | 0.991 | 0.917 | 0.809 | **0.859** | 0.967 |

⭐ **Лучшая модель: Random Forest** — максимальный **Recall (0.853)** при высоком **ROC-AUC (0.984)**.  
Пропуск отказа (FN) в промышленности дороже ложной тревоги, поэтому Recall — главный критерий.

Актуальные цифры всегда в `models/metrics.json`. Модель: `models/best_model.joblib`.

---

## 🖼️ Скриншоты дашборда

> Вставьте сюда скриншоты после запуска Streamlit (для портфолио и защиты).

### Вкладка «Обзор проекта»

```
[СКРИНШОТ: app — вкладка Обзор проекта]
reports/figures/screenshot_overview.png
```

### Вкладка «Анализ данных»

```
[СКРИНШОТ: app — вкладка Анализ данных]
reports/figures/screenshot_eda.png
```

### Вкладка «Предсказание отказа»

```
[СКРИНШОТ: app — вкладка Предсказание (зелёный / жёлтый / красный риск)]
reports/figures/screenshot_prediction.png
```

### Вкладка «Мониторинг модели»

```
[СКРИНШОТ: app — метрики, confusion matrix, feature importance]
reports/figures/screenshot_monitoring.png
```

### Графики из pipeline

| Файл | Содержание |
|------|------------|
| `reports/figures/target_distribution.png` | Баланс классов |
| `reports/figures/model_comparison.png` | Сравнение моделей |
| `reports/figures/confusion_matrix.png` | CM лучшей модели |
| `reports/figures/feature_importance.png` | Важность признаков |
| `reports/figures/correlation_matrix.png` | Корреляции (из ноутбука) |

---

## 🛠️ Стек технологий

- **Python 3.9+**
- **pandas**, **numpy**, **scikit-learn**, **XGBoost**
- **matplotlib**, **seaborn**, **plotly**
- **Streamlit** — интерактивный промышленный дашборд
- **joblib** — сериализация модели
- **Jupyter** — EDA и эксперименты
- **pathlib** — пути без хардкода

---

## ✨ Возможные улучшения

1. **SHAP / LIME** — локальные объяснения предсказания для инженера  
2. **Подбор порога** decision threshold под стоимость FN/FP  
3. **SMOTE / undersampling** — дополнительные стратегии дисбаланса  
4. **Мультиклассовая** модель типов отказа (TWF/HDF/PWF/OSF)  
5. **Онлайн-мониторинг**: интеграция с MQTT / OPC-UA / SCADA  
6. **MLOps**: MLflow, версионирование данных, CI на pytest  
7. **Time-series** постановка, если появятся временные метки с линии  
8. **Калибровка вероятностей** (Platt / Isotonic) для риск-скоринга  

---

## 📝 Замечания для комиссии / преподавателей

- Код модульный (`src/`), с **type hints** и **docstring**’ами  
- Комментарии на **русском** в ключевых местах  
- Пути через **pathlib**, без хардкода абсолютных путей  
- Явная обработка отсутствия датасета и модели  
- Промышленный контекст отражён в EDA, FE, выборе метрик и UI  
- Воспроизводимость: `random_state=42`, `stratify`, фиксированный пайплайн  

---

## 📄 Лицензия данных

Датасет AI4I 2020 распространяется согласно условиям UCI ML Repository.  
Проектный код — учебный / портфолио.

---

## 👤 Автор

Студенческий портфолио-проект · трек «Цифровые технологии в промышленности»

```bash
# Быстрый старт
pip install -r requirements.txt
python train_pipeline.py
streamlit run app/streamlit_app.py
```
