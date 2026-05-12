import pandas as pd
import json
from datetime import datetime

INSIGHTS_FILE = "mi_insights.json"


def generate_mi_insights(tickets):

    if not tickets:
        return

    df = pd.DataFrame(tickets)

    # SAFETY
    if df.empty:
        return

    # HANDLE EMPTY COLUMNS
    if "category" not in df.columns:
        df["category"] = "Unknown"

    if "subcategory" not in df.columns:
        df["subcategory"] = "Unknown"

    total_mi = len(df)

    # =========================
    # CATEGORY COUNTS
    # =========================
    category_counts = (
        df["category"]
        .fillna("Unknown")
        .value_counts()
        .reset_index()
    )

    category_counts.columns = ["category", "count"]

    category_counts["percentage"] = (
        category_counts["count"] / total_mi * 100
    ).round(2)

    # =========================
    # SUBCATEGORY COUNTS
    # =========================
    subcategory_counts = (
        df["subcategory"]
        .fillna("Unknown")
        .value_counts()
        .reset_index()
    )

    subcategory_counts.columns = ["subcategory", "count"]

    subcategory_counts["percentage"] = (
        subcategory_counts["count"] / total_mi * 100
    ).round(2)

    # =========================
    # TOP CATEGORY
    # =========================
    top_category = category_counts.iloc[0]["category"]
    top_percentage = category_counts.iloc[0]["percentage"]

    # =========================
    # AI SUMMARY
    # =========================
    ai_summary = (
        f"Most future Major Incidents are expected from "
        f"{top_category} category with "
        f"{top_percentage}% probability."
    )

    # =========================
    # FINAL JSON
    # =========================
    insights = {
        "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

        "total_predicted_mi": total_mi,

        "top_category": top_category,

        "top_category_percentage": float(top_percentage),

        "category_analysis":
            category_counts.to_dict(orient="records"),

        "subcategory_analysis":
            subcategory_counts.to_dict(orient="records"),

        "ai_summary": ai_summary
    }

    with open(INSIGHTS_FILE, "w") as f:
        json.dump(insights, f, indent=4)

    return insights