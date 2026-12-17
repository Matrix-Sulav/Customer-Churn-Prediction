"""EDA figures and summary for the raw, labeled customer data."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def create_eda(data: pd.DataFrame, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")
    insights = {"customers": len(data), "churn_rate": float(data["Churn"].mean()),
                "churned": int(data["Churn"].sum()), "retained": int((data["Churn"] == 0).sum())}
    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4)); sns.countplot(data=data, x="Churn", ax=ax)
    ax.set(title="Customer churn distribution", xlabel="Churn (0 = No, 1 = Yes)", ylabel="Customers")
    save(fig, "churn_distribution.png")
    for col in ["Contract", "PaymentMethod", "InternetService"]:
        if col in data:
            fig, ax = plt.subplots(figsize=(9, 4)); sns.barplot(data=data, x=col, y="Churn", errorbar=None, ax=ax)
            ax.set(title=f"Churn rate by {col}", ylabel="Churn rate", xlabel=col); ax.tick_params(axis="x", rotation=20)
            save(fig, f"churn_by_{col.lower()}.png")
    for col in ["tenure", "MonthlyCharges"]:
        if col in data:
            fig, ax = plt.subplots(figsize=(8, 4)); sns.histplot(data=data, x=col, hue="Churn", bins=30,
                                                                    stat="density", common_norm=False, ax=ax)
            ax.set(title=f"{col} distribution by churn", ylabel="Density"); save(fig, f"{col.lower()}_by_churn.png")
    numeric = data.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(9, 7)); sns.heatmap(numeric.corr(), cmap="vlag", center=0, ax=ax)
    ax.set(title="Numeric feature correlation (associations only)"); save(fig, "numeric_correlation.png")
    return insights
