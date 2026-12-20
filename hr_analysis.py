"""HR analytics: attrition drivers, pay equity and an attrition-risk model.

Usage:
    python generate_data.py
    python hr_analysis.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
DATA, CHARTS = HERE / "data", HERE / "charts"


def load() -> pd.DataFrame:
    return pd.read_csv(DATA / "employees.csv", parse_dates=["hire_date"])


def attrition_by(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby(col)["left_company"].mean().sort_values(ascending=False)


def pay_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Median salary by gender within the same department and level (like-for-like)."""
    p = df.pivot_table(index=["department", "level"], columns="gender",
                       values="monthly_salary", aggfunc="median")
    p["gap_%"] = ((p["Male"] - p["Female"]) / p["Male"] * 100).round(1)
    return p


def risk_model(df: pd.DataFrame):
    X = pd.get_dummies(df[["department", "level", "tenure_years", "monthly_salary",
                           "months_since_raise", "overtime", "satisfaction", "performance", "age"]],
                       drop_first=True)
    y = df["left_company"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.25, random_state=0, stratify=y)
    model = RandomForestClassifier(n_estimators=300, max_depth=6, class_weight="balanced",
                                   random_state=0).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    report = classification_report(y_te, model.predict(X_te), target_names=["Stayed", "Left"])
    importance = pd.Series(model.feature_importances_, X.columns).sort_values(ascending=False)
    current = df[~df["left_company"]].copy()
    current["risk_score"] = model.predict_proba(X.loc[current.index])[:, 1].round(2)
    return auc, report, importance, current


def plot(df: pd.DataFrame, importance: pd.Series) -> None:
    CHARTS.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, title in zip(axes, ["department", "satisfaction", "overtime"],
                              ["By department", "By satisfaction (1-5)", "By overtime"]):
        s = attrition_by(df, col).sort_index() if col != "department" else attrition_by(df, col)
        labels = s.index.map({True: "Yes", False: "No"}) if col == "overtime" else s.index.astype(str)
        ax.bar(labels, s.values * 100, color="#c05621")
        ax.set_title(title)
        ax.set_ylabel("Attrition %")
        if col == "department":
            plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    fig.suptitle("Who is leaving?")
    fig.tight_layout()
    fig.savefig(CHARTS / "attrition_drivers.png", dpi=120)
    plt.close(fig)

    top = importance.head(8)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top.index, top.values, color="#2c7a7b")
    ax.set_title("What predicts leaving (model feature importance)")
    fig.tight_layout()
    fig.savefig(CHARTS / "attrition_model_importance.png", dpi=120)
    plt.close(fig)


def main() -> None:
    df = load()
    print(f"Employees: {len(df)}   Overall attrition: {df['left_company'].mean():.1%}\n")
    print("=== Attrition by department ===")
    print(attrition_by(df, "department").map("{:.1%}".format).to_string())
    print("\n=== Attrition with vs without overtime ===")
    print(attrition_by(df, "overtime").map("{:.1%}".format).to_string())

    gap = pay_gap(df)
    print(f"\n=== Pay equity (like-for-like) ===\nMedian gender gap across dept/level: {gap['gap_%'].median():.1f}%")
    flagged = gap[gap["gap_%"].abs() > 5]
    print(f"Groups with a gap over 5% to review: {len(flagged)}")

    auc, report, importance, current = risk_model(df)
    print(f"\n=== Attrition risk model ===\nROC AUC: {auc:.2f}\n{report}")
    watch = current.sort_values("risk_score", ascending=False).head(30)
    watch[["employee_id", "department", "level", "satisfaction", "overtime",
           "months_since_raise", "risk_score"]].to_csv(DATA / "retention_watchlist.csv", index=False)
    print("Saved 30 highest-risk current employees -> data/retention_watchlist.csv")

    plot(df, importance)
    print("Charts saved to charts/")


if __name__ == "__main__":
    main()
