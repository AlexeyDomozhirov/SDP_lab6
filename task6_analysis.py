import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from pathlib import Path
from scipy import stats

base = Path(__file__).resolve().parent
raw = base / "used_cars_dataset_v2.csv"
out_csv = base / "used_cars_preprocessed.csv"


def fmt(value):
    return f"{value:,.0f}".replace(",", " ")


print("Задание 3")
df = pd.read_csv(raw)
print(f"Размер: {fmt(len(df))} строк, {df.shape[1]} столбцов")

print("Первые 5 строк")
print(df.head().to_string())

print("Последние 5 строк")
print(df.tail().to_string())

print("Типы данных")
df.info()

print("Статистика")
print(df.describe(include="all").T.to_string())

print("Дубликаты")
print(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print(f"После удаления: {fmt(len(df))} строк")

print("Задание 4")
ids = [
    column
    for column in df.columns
    if column.lower() == "id"
    or column.lower().endswith("_id")
    or column.lower().startswith("unnamed")
]
print("ID-столбцы:", ids if ids else "нет")
if ids:
    df = df.drop(columns=ids)
df = df.rename(columns={"AskPrice": "Price_INR", "kmDriven": "Mileage_km"})
print("AskPrice -> Price_INR, kmDriven -> Mileage_km")
print("Столбцы:", ", ".join(df.columns))

print("Приведение типов")
df["Mileage_km"] = pd.to_numeric(
    df["Mileage_km"].str.replace(" km", "", regex=False).str.replace(",", "", regex=False),
    errors="coerce",
)
df["Price_INR"] = pd.to_numeric(
    df["Price_INR"].str.replace("₹", "", regex=False).str.replace(",", "", regex=False).str.strip(),
    errors="coerce",
)
print(df[["Mileage_km", "Price_INR"]].describe().T.to_string())

print("Задание 5a")
fig, ax = plt.subplots(figsize=(10, 6))
mileage = df.loc[df["Mileage_km"] <= 250_000, "Mileage_km"]
sns.histplot(mileage, bins=45, kde=True, color="#3b6ea5", edgecolor="white", linewidth=0.4, ax=ax)
median = df["Mileage_km"].median()
mean = df["Mileage_km"].mean()
ax.axvline(median, color="#d1495b", linestyle="--", linewidth=2, label=f"Медиана: {fmt(median)} км")
ax.axvline(mean, color="#edae49", linestyle="-.", linewidth=2, label=f"Среднее: {fmt(mean)} км")
ax.set_xlim(0, 250_000)
ax.set_xlabel("Пробег, км")
ax.set_ylabel("Количество автомобилей")
ax.set_title("Распределение пробега подержанных автомобилей")
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f} тыс."))
ax.legend()
fig.tight_layout()
fig.savefig(base / "fig1_histogram_mileage.png", dpi=150)
plt.close(fig)
print("Сохранено: fig1_histogram_mileage.png")

print("Задание 5b")
fig, ax = plt.subplots(figsize=(10, 6))
sns.boxplot(y=df["Price_INR"], color="#4c9f70", width=0.35, ax=ax, fliersize=3)
ax.set_yscale("log")
ax.set_ylabel("Цена, INR (логарифмическая шкала)")
ax.set_title("Распределение цены автомобилей")
ax.yaxis.set_major_formatter(
    FuncFormatter(lambda value, _: f"{value / 1e6:g} млн" if value >= 1e6 else f"{value / 1e3:g} тыс.")
)
q1, median, q3 = df["Price_INR"].quantile([0.25, 0.5, 0.75])
ax.text(
    0.03,
    0.97,
    f"Медиана: {fmt(median)} INR\nQ1: {fmt(q1)} INR\nQ3: {fmt(q3)} INR",
    transform=ax.transAxes,
    va="top",
    bbox={"boxstyle": "round", "fc": "white", "ec": "#cccccc"},
)
fig.tight_layout()
fig.savefig(base / "fig2_boxplot_price.png", dpi=150)
plt.close(fig)
print("Сохранено: fig2_boxplot_price.png")

print("Задание 5c")
counts = df["FuelType"].value_counts()
labels = [f"{fuel}\n{fmt(count)} шт." for fuel, count in counts.items()]
fig, ax = plt.subplots(figsize=(8.5, 7))
wedges, texts, autotexts = ax.pie(
    counts.values,
    labels=labels,
    autopct="%1.1f%%",
    colors=["#4e79a7", "#f28e2b", "#59a14f", "#b07aa1"],
    startangle=90,
    counterclock=False,
    wedgeprops={"width": 0.55, "edgecolor": "white", "linewidth": 2},
    pctdistance=0.78,
)
for autotext in autotexts:
    autotext.set_color("white")
    autotext.set_fontweight("bold")
ax.set_title("Распределение автомобилей по типу топлива")
ax.text(0, 0, f"Всего\n{fmt(len(df))}", ha="center", va="center", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(base / "fig3_pie_fueltype.png", dpi=150)
plt.close(fig)
print("Сохранено: fig3_pie_fueltype.png")

print("Задание 5d")
numeric = ["Year", "Age", "Mileage_km", "Price_INR"]
correlation = df[numeric].corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(
    correlation,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.8,
    linecolor="white",
    ax=ax,
)
ax.set_title("Матрица корреляции числовых признаков")
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
fig.tight_layout()
fig.savefig(base / "fig4_heatmap_correlation.png", dpi=150)
plt.close(fig)
print("Сохранено: fig4_heatmap_correlation.png")
print(correlation.round(3).to_string())

print("Задание 5e")
fig, ax = plt.subplots(figsize=(10, 6))
sns.countplot(
    data=df,
    x="Transmission",
    hue="Owner",
    order=["Manual", "Automatic"],
    hue_order=["first", "second"],
    palette=["#4e79a7", "#f28e2b"],
    ax=ax,
)
for container in ax.containers:
    ax.bar_label(container, padding=2)
ax.set_xlabel("Тип коробки передач")
ax.set_ylabel("Количество автомобилей")
ax.set_title("Количество автомобилей по типу коробки передач и числу владельцев")
ax.legend(title="Владельцы")
ax.set_ylim(0, 4300)
fig.tight_layout()
fig.savefig(base / "fig5_countplot_transmission_owner.png", dpi=150)
plt.close(fig)
print("Сохранено: fig5_countplot_transmission_owner.png")
print(pd.crosstab(df["Transmission"], df["Owner"]).to_string())

print("Задание 6")
missing = df.isna().sum()
print(missing[missing > 0].to_string())
print("Всего пропусков:", missing.sum())

for column in df.columns[df.isna().any()]:
    series = df[column]
    if pd.api.types.is_integer_dtype(series):
        value = series.median()
        rule = "медиана"
    elif pd.api.types.is_float_dtype(series):
        non_null = series.dropna()
        if np.allclose(non_null, non_null.round()):
            value = series.median()
            rule = "медиана"
        else:
            value = series.mean()
            rule = "среднее"
    else:
        value = series.mode().iloc[0]
        rule = "мода"
    if isinstance(value, str):
        print(f"{column}: {rule} = {value}")
    else:
        print(f"{column}: {rule} = {fmt(value)}")
    df[column] = series.fillna(value)

df["Mileage_km"] = df["Mileage_km"].astype("int64")
print("Пропусков после:", df.isna().sum().sum())

print("Задание 7")
sample = df["Price_INR"].iloc[:200]
statistic, p_value = stats.normaltest(sample)
print(f"n = {len(sample)}")
print(f"statistic = {statistic:.4f}")
print(f"p-value = {p_value:.3e}")
print("Нормальность:", "отклоняется" if p_value < 0.05 else "не отклоняется")

print("Задание 8")
categorical = ["Brand", "model", "Transmission", "Owner", "FuelType", "PostedDate"]
print("Категориальные признаки:", categorical)
df = pd.get_dummies(df, columns=categorical, dtype=int)
print(f"Итог: {fmt(len(df))} строк, {df.shape[1]} столбцов")
print("Dummy-столбцов:", df.shape[1] - 5)
print("AdditionInfo сохранён:", "AdditionInfo" in df.columns)

print("Задание 9")
df.to_csv(out_csv, index=False)
print("Сохранено:", out_csv.name)
print(f"Размер: {out_csv.stat().st_size / 1024 / 1024:.2f} МБ")
print(f"Строк: {fmt(len(df))}; столбцов: {df.shape[1]}")
