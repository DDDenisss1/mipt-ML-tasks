# 🎓 mipt-ML-tasks

> **Учебные задачи по курсу "Машинное обучение на больших объемах данных"**  
> ФПМИ МФТИ, 2026 | ДПО «Разработчик Big Data»

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-2.2.3-green)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.3.5-blue)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.17.0-blue)](https://scipy.org/)
[![implicit](https://img.shields.io/badge/implicit-0.7.3-orange)](https://github.com/benfred/implicit)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange)](https://scikit-learn.org/)
[![pytest](https://img.shields.io/badge/pytest-8.3.5-green)](https://docs.pytest.org/)

Версии библиотек соответствуют `requirements.txt` и `requirements-dev.txt`; Python 3.12 — проверенное окружение.

---

## ℹ️ О репозитории

Этот репозиторий содержит **решения домашних заданий** по машинному обучению на больших данных в рамках курса ФПМИ МФТИ.

Здесь представлены:
- ✅ **RecSys**: рекомендательная система музыкального сервиса Botify (Collaborative Filtering, EASE, Item–Item KNN, implicit ALS)
- 📚 **GNN (Graph Neural Networks)**: последующая тема курса, решения пока не опубликованы
- 📚 **LLM (Large Language Models)**: последующая тема курса, решения пока не опубликованы

Каждое решение включает:
- Исходный код (Python скрипты/ноутбуки)
- Подробную документацию с разбором архитектуры моделей
- Описание эксперимента, подбора параметров и итоговых метрик
- Синтетические сэмплы данных для воспроизводимости

---

## 📂 Выполненные проекты

| Проект | Реализация | Результат из учебного отчёта |
|---|---|---|
| [RecSys 01 — ранжирование](RecSys/01/) | EASE, Item-Item KNN, implicit ALS, ансамбль оценок | Private NDCG 0.97082 против 0.94016 (LightFM; +0.03066) |
| [RecSys 02 — A/B-эксперимент](RecSys/02/) | User-Based CF, ALS, Flask/Redis, статистика Уэлча | +16.50% к средней длительности сессии против User-Based в симуляторе |

[Чему я научился](RecSys/README.md) — подробное описание подходов и инженерных навыков.

GNN и LLM — последующие темы курса; решения этих заданий пока не опубликованы.

## 🚀 Быстрый старт

Проверено с Python 3.12. Из корня репозитория:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

В Windows PowerShell используйте `.\.venv\Scripts\Activate.ps1` вместо `source`.

- [Запуск офлайн-моделей на примере](RecSys/01/README.md).
- [Запуск обучения и анализа A/B на примере](RecSys/02/README.md).
- [Объём проверок и ограничения](tests/README.md).

Для демонстрации используются небольшие **синтетические** данные, не исходные
учебные взаимодействия. Они позволяют проверить код, но не воспроизвести NDCG
лидерборда и эффекты исторических A/B-экспериментов. Сервис Botify, исходный
симулятор, закрытые данные и конфигурация учебной инфраструктуры не включены.


---

## ✅ Что можно делать

📖 Изучать код и документацию для образовательных целей

💡 Использовать как референс при решении похожих задач

💬 Обсуждать подходы и архитектуры

⭐ Добавлять репозиторий в избранное


## ❌ Что нельзя делать

🚫 Выдавать решения за свои собственные при сдаче работ

🚫 Использовать для нечестного получения оценок

🚫 Коммерческое использование без согласования

Отдельная открытая лицензия не заявлена; права на сторонние материалы принадлежат их правообладателям.


## 🔗 Другие учебные проекты

- [mipt-big-data-tasks](https://github.com/DDDenisss1/mipt-big-data-tasks) — хранение и обработка больших данных.
- [mipt-tpos-tasks](https://github.com/DDDenisss1/mipt-tpos-tasks) — Linux, Docker, Ansible, CI/CD.
