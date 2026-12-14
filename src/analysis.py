"""Exploratory data analysis of the Palmer Penguins dataset.

Run from the project root:
    python src/analysis.py

Outputs charts to figures/ and summary tables to results/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "penguins.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
PALETTE = {"Adelie": "#E07A1F", "Chinstrap": "#8E44AD", "Gentoo": "#1F8A8A"}

sns.set_theme(style="whitegrid")


def load_and_clean() -> pd.DataFrame:
    if not DATA.exists():
        # First run: fetch the dataset from the palmerpenguins package and keep a copy.
        from palmerpenguins import load_penguins
        DATA.parent.mkdir(exist_ok=True)
        load_penguins().to_csv(DATA, index=False)
    df = pd.read_csv(DATA)
    print(f"Raw rows: {len(df)}")
    print("Missing values per column:\n", df.isna().sum(), "\n")
    df = df.dropna()
    print(f"Rows after dropping missing values: {len(df)}\n")
    return df


def summarise(df: pd.DataFrame) -> None:
    counts = pd.crosstab(df["species"], df["island"])
    counts.to_csv(RES / "species_by_island.csv")
    print("Penguins per species and island:\n", counts, "\n")

    means = df.groupby("species")[NUMERIC].mean().round(1)
    means.to_csv(RES / "species_means.csv")
    print("Average measurements by species:\n", means, "\n")

    sex_mass = df.groupby(["species", "sex"])["body_mass_g"].mean().unstack().round(0)
    sex_mass.to_csv(RES / "body_mass_by_sex.csv")
    print("Average body mass (g) by species and sex:\n", sex_mass, "\n")


def plot_counts(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.countplot(data=df, x="island", hue="species", palette=PALETTE, ax=ax)
    ax.set_title("Penguins observed per island")
    ax.set_xlabel("")
    ax.set_ylabel("Number of penguins")
    fig.tight_layout()
    fig.savefig(FIG / "01_species_by_island.png", dpi=110)
    plt.close(fig)


def plot_bill_scatter(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="bill_length_mm", y="bill_depth_mm",
                    hue="species", palette=PALETTE, s=40, alpha=0.8, ax=ax)
    ax.set_title("Bill length vs bill depth")
    ax.set_xlabel("Bill length (mm)")
    ax.set_ylabel("Bill depth (mm)")
    fig.tight_layout()
    fig.savefig(FIG / "02_bill_length_vs_depth.png", dpi=110)
    plt.close(fig)


def plot_mass_box(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=df, x="species", y="body_mass_g", hue="sex",
                palette={"female": "#F4A261", "male": "#2A6F97"}, ax=ax)
    ax.set_title("Body mass by species and sex")
    ax.set_xlabel("")
    ax.set_ylabel("Body mass (g)")
    fig.tight_layout()
    fig.savefig(FIG / "03_body_mass_by_sex.png", dpi=110)
    plt.close(fig)


def plot_correlation(df: pd.DataFrame) -> None:
    corr = df[NUMERIC].corr().round(2)
    corr.to_csv(RES / "correlation.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Correlation between measurements")
    fig.tight_layout()
    fig.savefig(FIG / "04_correlation_heatmap.png", dpi=110)
    plt.close(fig)


def classify_species(df: pd.DataFrame) -> None:
    X = df[NUMERIC]
    y = df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"Random forest accuracy on test set: {acc:.1%}\n")

    importance = (pd.Series(model.feature_importances_, index=NUMERIC)
                  .sort_values(ascending=False).round(3))
    importance.to_csv(RES / "feature_importance.csv", header=["importance"])
    print("Feature importance:\n", importance, "\n")

    labels = sorted(y.unique())
    cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=labels),
                      index=labels, columns=labels)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(f"Species prediction (accuracy {acc:.1%})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIG / "05_confusion_matrix.png", dpi=110)
    plt.close(fig)

    (RES / "model_accuracy.txt").write_text(f"{acc:.4f}\n")


def main() -> None:
    df = load_and_clean()
    summarise(df)
    plot_counts(df)
    plot_bill_scatter(df)
    plot_mass_box(df)
    plot_correlation(df)
    classify_species(df)
    print(f"Charts saved to {FIG}")


if __name__ == "__main__":
    main()
