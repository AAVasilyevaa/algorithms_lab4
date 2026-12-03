"""ЛР № 4. Запуск: python lab4.py (нужны numpy и matplotlib)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent
CONTENT = [3.9, 6.5, 3.7, 4.5, 5.0, 5.8, 3.3, 6.2, 3.6, 3.9, 5.1, 6.4,
           4.2, 4.9, 6.0, 5.4, 4.4, 3.8, 6.7, 4.6, 4.3, 6.3, 5.2, 6.4,
           6.2, 5.5, 2.7, 2.8, 5.4, 5.8, 6.6, 5.3, 4.2, 4.3, 4.0, 5.4]
HARDNESS = [56, 55, 43, 55, 46, 54, 42, 63, 48, 45, 50, 58,
            50, 54, 52, 50, 60, 53, 63, 51, 45, 60, 48, 61,
            56, 46, 41, 43, 58, 60, 61, 55, 46, 53, 51, 56]
AD_COST = [18, 22, 35, 28, 36, 24, 32, 38, 52, 46, 48, 54]
INCOME = [36, 47, 50, 44, 52, 48, 55, 51, 56, 60, 58, 65]
YEARS = np.arange(2011, 2022)
TOURISTS = [13062, 14019, 14583, 15590, 20135, 20534, 25292, 28074,
            28302, 27328, 28979]


def regression(x, y):
    """МНК для прямой a + bx и описательные характеристики таблицы."""
    x, y = np.asarray(x), np.asarray(y)
    dx, dy = x - x.mean(), y - y.mean()
    covariance = np.mean(dx * dy)
    sx, sy = x.std(), y.std()
    b = covariance / np.mean(dx ** 2)
    a = y.mean() - b * x.mean()
    residuals = y - (a + b * x)
    r2 = 1 - np.sum(residuals ** 2) / np.sum(dy ** 2)
    return a, b, covariance, sx, sy, covariance / (sx * sy), r2


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def save_plot(fig, ax, filename):
    ax.grid(alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170)
    plt.close(fig)


def main():
    a, b, cov, sx, sy, r, r2 = regression(CONTENT, HARDNESS)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(CONTENT, HARDNESS, label="Наблюдения", color="#24658a")
    bounds = np.array([min(CONTENT), max(CONTENT)])
    ax.plot(bounds, a + b * bounds, label="Линия регрессии", color="#b94b24")
    ax.set(xlabel="Содержание компонента, %", ylabel="Твёрдость по Роквеллу")
    save_plot(fig, ax, "hardness.png")

    ai, bi, _, _, _, ri, _ = regression(AD_COST, INCOME)
    income40 = ai + bi * 40
    cost70 = (70 - ai) / bi

    # Начало отсчёта в 2011 году делает свободный член интерпретируемым.
    t = YEARS - 2011
    at, bt, _, _, _, _, trend_r2 = regression(t, TOURISTS)
    prediction = at + bt * (2022 - 2011)
    actual = 29547
    error = abs(prediction - actual) / actual * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(YEARS, TOURISTS, "o-", label="Данные таблицы 3", color="#24658a")
    trend = at + bt * t
    ax.plot(YEARS, trend, color="#b94b24",
            label=f"Тренд: ŷ = {number(at, 2)} + {number(bt, 2)}t,  R² = {number(trend_r2)}")
    ax.plot([2021, 2022], [trend[-1], prediction], "--", color="#b94b24")
    ax.scatter(2022, prediction, marker="D", color="#b94b24", label="Прогноз на 2022 г.")
    ax.scatter(2022, actual, marker="s", color="#24658a", label="Факт за 2022 г.")
    ax.set(xlabel="Год (t = год − 2011)", ylabel="Размещено туристов, тыс. чел.", xticks=range(2011, 2023))
    save_plot(fig, ax, "tourists.png")

    report = f"""# Лабораторная работа № 4. Корреляционный и регрессионный анализ

## 1. Содержание компонента и твёрдость сырья

По 36 парам таблицы 1 найдём средние: x̄ = {number(np.mean(CONTENT))} %, ȳ = {number(np.mean(HARDNESS))} ед. по шкале Роквелла. Обозначим отклонения от средних через Δxᵢ и Δyᵢ. Для описания наблюдений используем делитель n = 36.

| Показатель | Формула | Значение |
|---|---|---:|
| Ковариация | Σ(Δxᵢ Δyᵢ) / n | {number(cov)} |
| Среднее квадратическое отклонение X | √(ΣΔxᵢ² / n) | {number(sx)} п. п. |
| Среднее квадратическое отклонение Y | √(ΣΔyᵢ² / n) | {number(sy)} ед. |
| Коэффициент Пирсона r | cov(X, Y) / (σₓ σᵧ) | {number(r)} |

Связь сильная и положительная. Образцы с большим содержанием компонента обычно имеют более высокую твёрдость.

Для прямой ŷ = a + bx метод наименьших квадратов минимизирует Σ(yᵢ − ŷᵢ)². Оценки параметров: b = Σ(Δxᵢ Δyᵢ) / ΣΔxᵢ² = {number(b)}, a = ȳ − bx̄ = {number(a)}. Получаем **ŷ = {number(a)} + {number(b)}x**. При увеличении содержания компонента на один процентный пункт расчётная твёрдость возрастает на {number(b, 2)} ед.

**R² = 1 − Σ(yᵢ − ŷᵢ)² / ΣΔyᵢ² = {number(r2)}.** Прямая объясняет {number(100*r2, 2)} % наблюдаемой вариации твёрдости. Разброс точек вокруг линии показывает, что по одному составу точную твёрдость образца определить нельзя.

![Корреляционное поле и линия регрессии](hardness.png)

## 2. Затраты авиакомпании на рекламу и доход

По 12 парам таблицы 2 коэффициент Пирсона **r = {number(ri)}**. Связь сильная и положительная. Уравнение МНК для дохода по затратам: **ŷ = {number(ai)} + {number(bi)}x**, где x измеряется в тыс. руб., ŷ — в млн руб.

- При затратах 40 тыс. руб. ожидаемый среднемесячный доход равен {number(ai)} + {number(bi)} × 40 ≈ **{number(income40, 2)} млн руб.**
- Для ожидаемого дохода 70 млн руб. решаем уравнение прямой относительно x. Получаем x = (70 − {number(ai)}) / {number(bi)} ≈ **{number(cost70, 2)} тыс. руб.** Это экстраполяция: в таблице затраты составляют от 18 до 54 тыс. руб.

## 3. Численность размещённых туристов

Для данных таблицы 3 положим t = год − 2011. По 11 наблюдениям за 2011–2021 годы методом наименьших квадратов получен тренд **ŷ = {number(at, 2)} + {number(bt, 2)}t** (тыс. чел.). Среднегодовой прирост по модели равен {number(bt, 2)} тыс. чел. Коэффициент детерминации **R² = {number(trend_r2)}**: тренд объясняет {number(100*trend_r2, 2)} % вариации численности за этот период.

Для 2022 года t = 11. Прогноз на один шаг вперёд составляет **{number(prediction, 2)} тыс. чел.** Фактическое значение из условия равно 29 547 тыс. чел. Прогноз завышен на {number(prediction-actual, 2)} тыс. чел. Относительная погрешность по формуле задания:

**δ = |{number(prediction, 2)} − 29 547| / 29 547 × 100 % = {number(error, 2)} %.**

![Динамика численности, линейный тренд и прогноз](tourists.png)
"""
    (OUT / "Отчёт.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
