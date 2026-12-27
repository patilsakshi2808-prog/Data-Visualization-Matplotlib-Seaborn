
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------- 1. Setup --------------------
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
custom_palette = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]

# -------------------- 2. Load dataset --------------------
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
df = pd.read_csv(url)

print("\nDATASET PREVIEW")
print(df.head())

print("\nDATASET INFORMATION")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

# Use a copy for charting and handle missing values in selected columns.
df["age"] = df["age"].fillna(df["age"].median())
df["fare"] = df["fare"].fillna(df["fare"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# -------------------- 3. Histogram --------------------
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=25, kde=True, color=custom_palette[1])
plt.title("Distribution of Titanic Passenger Ages", fontsize=14, weight="bold")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_age_histogram.png", dpi=300)
plt.close()

# -------------------- 4. Bar chart --------------------
plt.figure(figsize=(8, 5))
sns.barplot(
    data=df, x="class", y="survived",
    hue="class", palette=custom_palette[:3],
    errorbar=None, legend=False
)
plt.title("Survival Rate by Passenger Class", fontsize=14, weight="bold")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_survival_by_class.png", dpi=300)
plt.close()

# -------------------- 5. Scatter plot --------------------
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df, x="age", y="fare", hue="survived",
    palette={0: custom_palette[4], 1: custom_palette[1]},
    alpha=0.7
)
plt.title("Passenger Age vs Fare", fontsize=14, weight="bold")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.legend(title="Survived", labels=["No", "Yes"])
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_age_vs_fare_scatter.png", dpi=300)
plt.close()

# -------------------- 6. Box plot --------------------
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="class", y="age", hue="class",
            palette=custom_palette[:3], legend=False)
plt.title("Age Distribution by Passenger Class", fontsize=14, weight="bold")
plt.xlabel("Passenger Class")
plt.ylabel("Age")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_age_by_class_boxplot.png", dpi=300)
plt.close()

# -------------------- 7. Correlation heatmap --------------------
numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()

plt.figure(figsize=(9, 6))
sns.heatmap(
    correlation, annot=True, cmap="YlGnBu",
    fmt=".2f", linewidths=0.5, square=True
)
plt.title("Titanic Dataset Correlation Heatmap", fontsize=14, weight="bold")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_correlation_heatmap.png", dpi=300)
plt.close()

# -------------------- 8. Save processed data --------------------
df.to_csv(OUTPUT_DIR / "titanic_visualization_data.csv", index=False)

print("\nCHARTS CREATED SUCCESSFULLY")
for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"- {file}")

print("\nProject 02: Data Visualization completed successfully!")
print(f"All charts and the processed dataset are saved in: {OUTPUT_DIR.resolve()}")
