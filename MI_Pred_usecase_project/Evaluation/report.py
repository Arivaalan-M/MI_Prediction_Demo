# Evaluation/report.py
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from Config.config import REPORT_DIR
import json
import tempfile
import os

def basic_dataset_info(df):
    info = {}
    info['shape'] = df.shape
    info['dtypes'] = df.dtypes.astype(str).to_dict()
    info['null_counts'] = df.isna().sum().to_dict()
    return info

def basic_plots_and_save(df, target_col, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    images = {}
    # Target distribution
    plt.figure()
    sns.countplot(x=target_col, data=df)
    plt.title("Target distribution")
    # Add counts on top of each bar
    for p in plt.gca().patches:
        height = p.get_height()
        plt.gca().annotate(f'{height}', 
                        (p.get_x() + p.get_width() / 2., height), 
                        ha='center', va='bottom')
    p1 = out_dir / "target_balance.png"
    plt.savefig(p1)
    plt.close()
    images['target_balance'] = str(p1)

    # Correlation heatmap for numeric
    num = df.select_dtypes(include=['number'])
    if num.shape[1] > 1:
        plt.figure(figsize=(6,6))
        sns.heatmap(num.corr(), annot=True, fmt=".2f")
        plt.title("Correlation Matrix")
        p2 = out_dir / "correlation.png"
        plt.savefig(p2)
        plt.close()
        images['correlation'] = str(p2)
    return images

def generate_pdf_report(df, target_col, results: dict, report_name: str = "report"):
    """
    results: dict per-algo -> contains metrics, cv score, best_params, etc.
    """
    out_dir = Path(REPORT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"{report_name}.pdf"
    doc = SimpleDocTemplate(str(report_file))
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("MI Prediction - Training Report", styles["Title"]))
    story.append(Spacer(1, 12))
    # dataset info
    info = basic_dataset_info(df)
    story.append(Paragraph(f"Dataset shape: {info['shape']}", styles["Normal"]))
    story.append(Paragraph("Data types:", styles["Heading3"]))
    for k, v in info['dtypes'].items():
        story.append(Paragraph(f"{k}: {v}", styles["Normal"]))
    story.append(Spacer(1, 12))

    # plots
    img_paths = basic_plots_and_save(df, target_col, out_dir / "temp_images")
    for k, p in img_paths.items():
        if Path(p).exists():
            story.append(Paragraph(k.replace("_", " ").title(), styles["Heading3"]))
            story.append(Image(str(p), width=400, height=250))
            story.append(Spacer(1, 12))

    # Add model results table
    story.append(Paragraph("Model Results", styles["Heading2"]))
    table_data = [["Model", "CV Score", "Accuracy", "Precision", "Recall", "F1", "ROC AUC"]]
    for algo, info in results.items():
        metrics = info.get("metrics", {})
        row = [
            algo,
            f"{info.get('cv_best_score', 'NA'):.4f}" if info.get('cv_best_score') is not None else "NA",
            f"{metrics.get('accuracy', 'NA'):.4f}" if metrics.get('accuracy') is not None else "NA",
            f"{metrics.get('precision', 'NA'):.4f}" if metrics.get('precision') is not None else "NA",
            f"{metrics.get('recall', 'NA'):.4f}" if metrics.get('recall') is not None else "NA",
            f"{metrics.get('f1', 'NA'):.4f}" if metrics.get('f1') is not None else "NA",
            f"{metrics.get('roc_auc', 'NA'):.4f}" if metrics.get('roc_auc') is not None else "NA",
        ]
        table_data.append(row)

    t = Table(table_data, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
    ]))
    story.append(t)
    story.append(Spacer(1, 12))

    # Append per-model images (confusion + roc)
    for algo, info in results.items():
        story.append(Paragraph(f"{algo} - Details", styles["Heading3"]))
        metrics = info.get("metrics", {})
        cm = metrics.get("confusion_matrix_img")
        roc = metrics.get("roc_img")
        if cm and Path(cm).exists():
            story.append(Image(str(cm), width=400, height=250))
            story.append(Spacer(1, 8))
        if roc and Path(roc).exists():
            story.append(Image(str(roc), width=400, height=250))
            story.append(Spacer(1, 8))

        # show best params
        bestp = info.get("best_params")
        if bestp:
            story.append(Paragraph("Best params:", styles["Normal"]))
            story.append(Paragraph(str(bestp), styles["Code"]))
            story.append(Spacer(1, 8))

    doc.build(story)
    return report_file
