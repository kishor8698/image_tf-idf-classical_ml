"""Final untouched Test-Set evaluation, visualizations, and Excel research report.

Class label convention:
    0 = Real News (REAL, negative class)
    1 = Fake News (FAKE, positive class)

Evaluates all 5 trained Pipelines (SVM, Random Forest, Decision Tree,
Logistic Regression, XGBoost) on the HELD-OUT Test Set for BOTH:
    - Experiment A (Primary): Raw OCR Marathi+English text
    - Experiment B (Ablation): Watermark & fact-check stamp scrubbed text

Generates publication-ready 300-DPI figures and a formatted Excel workbook
(`outputs/results/research_summary.xlsx`) ready to present to your Ph.D. guide.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import seaborn as sns
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DATASET_AUDIT_CSV,
    FIGURES_DIR,
    LABEL_FAKE,
    LABEL_REAL,
    MODELS_DEBIASED_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    SPLIT_SUMMARY_CSV,
    TEST_CSV,
    ensure_directories,
)
from src.text_preprocessing import sanitize_for_excel

MODEL_SPECS = [
    ("svm", "Support Vector Machine (SVM)"),
    ("random_forest", "Random Forest"),
    ("decision_tree", "Decision Tree"),
    ("logistic_regression", "Logistic Regression"),
    ("xgboost", "XGBoost"),
]

MODEL_SHORT = {
    "svm": "SVM",
    "random_forest": "Random Forest",
    "decision_tree": "Decision Tree",
    "logistic_regression": "Logistic Reg.",
    "xgboost": "XGBoost",
}


def pick_devanagari_font() -> str:
    """Pick an installed Windows font that supports Devanagari glyphs cleanly."""
    preferred = ["Nirmala UI", "Mangal", "Noto Sans Devanagari", "Aparajita", "Kohinoor Devanagari"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in available:
            return name
    return "DejaVu Sans"


def evaluate_experiment(
    experiment_name: str,
    text_col: str,
    valid_flag_col: str,
    test_df_full: pd.DataFrame,
    models_dir: Path,
    prefix: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], List[str]]:
    """Run final evaluation on untouched test split."""
    test_df = test_df_full[test_df_full[valid_flag_col] == 1].copy().reset_index(drop=True)
    X_test = test_df[text_col].astype(str).values
    y_test = test_df["label"].astype(int).values

    metric_rows: List[Dict[str, Any]] = []
    cm_rows: List[Dict[str, Any]] = []
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    report_blocks: List[str] = [
        f"EXPERIMENT: {experiment_name}",
        f"Test set size: {len(test_df)} articles (Real News [0] = {(y_test == LABEL_REAL).sum()}, Fake News [1] = {(y_test == LABEL_FAKE).sum()})",
        "Positive class: 1 = Fake News | Negative class: 0 = Real News",
        "=" * 78,
    ]

    for slug, display_name in MODEL_SPECS:
        model_path = models_dir / f"{slug}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found: {model_path}. Run train_models.py first.")

        pipe = joblib.load(model_path)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE])
        tn, fp, fn, tp = cm.ravel()

        acc = float(accuracy_score(y_test, y_pred))
        prec_fake = float(precision_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0))
        rec_fake = float(recall_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0))
        f1_fake = float(f1_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        auc = float(roc_auc_score(y_test, y_prob))

        fpr, tpr, _ = roc_curve(y_test, y_prob, pos_label=LABEL_FAKE)
        roc_data[slug] = (fpr, tpr, np.array([auc]))

        metric_rows.append(
            {
                "Experiment": experiment_name,
                "Model": display_name,
                "Model_Slug": slug,
                "Test_Samples": int(len(y_test)),
                "Accuracy": round(acc, 4),
                "Precision_Fake": round(prec_fake, 4),
                "Recall_Fake": round(rec_fake, 4),
                "F1_Fake": round(f1_fake, 4),
                "F1_Macro": round(f1_macro, 4),
                "F1_Weighted": round(f1_weighted, 4),
                "ROC_AUC": round(auc, 4),
                "TN_Real_as_Real": int(tn),
                "FP_Real_as_Fake": int(fp),
                "FN_Fake_as_Real": int(fn),
                "TP_Fake_as_Fake": int(tp),
            }
        )

        cm_rows.append(
            {
                "Experiment": experiment_name,
                "Model": display_name,
                "True_Real_Pred_Real_TN": int(tn),
                "True_Real_Pred_Fake_FP": int(fp),
                "True_Fake_Pred_Real_FN": int(fn),
                "True_Fake_Pred_Fake_TP": int(tp),
            }
        )

        cls_report = classification_report(
            y_test,
            y_pred,
            labels=[LABEL_REAL, LABEL_FAKE],
            target_names=["Real News (0)", "Fake News (1)"],
            digits=4,
            zero_division=0,
        )
        report_blocks.append(f"\nModel: {display_name}")
        report_blocks.append("-" * 78)
        report_blocks.append(cls_report)
        report_blocks.append(f"ROC-AUC (Fake News = 1): {auc:.4f}")
        report_blocks.append(f"Confusion Matrix [rows=Actual, cols=Predicted]: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

        # Individual confusion matrix figure (save for primary Experiment A, and prefixed for B)
        plot_single_cm(
            cm=cm,
            title=f"{display_name}\n({experiment_name.replace('_', ' ')})",
            subtitle=f"Acc={acc:.4f} | Prec={prec_fake:.4f} | Rec={rec_fake:.4f} | F1={f1_fake:.4f} | AUC={auc:.4f}",
            out_path=FIGURES_DIR / f"{prefix}confusion_matrix_{slug}.png",
        )

    results_df = pd.DataFrame(metric_rows).sort_values("F1_Macro", ascending=False).reset_index(drop=True)
    cm_df = pd.DataFrame(cm_rows)

    results_df.to_csv(RESULTS_DIR / f"{prefix}test_results.csv", index=False, encoding="utf-8-sig")
    cm_df.to_csv(RESULTS_DIR / f"{prefix}confusion_matrices.csv", index=False, encoding="utf-8-sig")
    (RESULTS_DIR / f"{prefix}classification_reports.txt").write_text("\n".join(report_blocks), encoding="utf-8")

    return results_df, cm_df, roc_data, report_blocks


def plot_single_cm(cm: np.ndarray, title: str, subtitle: str, out_path: Path) -> None:
    """Save a high-DPI annotated confusion matrix with counts and row percentages."""
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0
    annot = np.array(
        [[f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
    )

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=300)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 12, "weight": "bold"},
        xticklabels=["Real News (0)", "Fake News (1)"],
        yticklabels=["Real News (0)", "Fake News (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=16)
    fig.text(0.5, 0.01, subtitle, ha="center", fontsize=8.5, color="#334155")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_all_cms_grid(cm_df: pd.DataFrame, metrics_df: pd.DataFrame, title: str, out_path: Path) -> None:
    """Save a clean 2x3 grid of all 5 models' confusion matrices."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.6), dpi=300)
    axes_flat = axes.ravel()

    metric_lookup = metrics_df.set_index("Model").to_dict(orient="index")
    for idx, (_, row) in enumerate(cm_df.iterrows()):
        ax = axes_flat[idx]
        model_name = row["Model"]
        cm = np.array(
            [
                [row["True_Real_Pred_Real_TN"], row["True_Real_Pred_Fake_FP"]],
                [row["True_Fake_Pred_Real_FN"], row["True_Fake_Pred_Fake_TP"]],
            ]
        )
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0
        annot = np.array([[f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=1.0,
            linecolor="white",
            annot_kws={"size": 10, "weight": "bold"},
            xticklabels=["Real (0)", "Fake (1)"],
            yticklabels=["Real (0)", "Fake (1)"],
            ax=ax,
        )
        m = metric_lookup[model_name]
        ax.set_title(
            f"{model_name}\nAcc={m['Accuracy']:.3f} | F1={m['F1_Fake']:.3f} | AUC={m['ROC_AUC']:.3f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    # Summary note in the 6th subplot cell
    ax_note = axes_flat[5]
    ax_note.axis("off")
    best = metrics_df.iloc[0]
    note_text = (
        "Class Label Convention\n"
        "• 0 = Real News (Negative)\n"
        "• 1 = Fake News (Positive)\n\n"
        "Top Model (by Macro-F1)\n"
        f"• {best['Model']}\n"
        f"• Accuracy : {best['Accuracy']:.4f}\n"
        f"• Precision: {best['Precision_Fake']:.4f}\n"
        f"• Recall   : {best['Recall_Fake']:.4f}\n"
        f"• F1 (Fake): {best['F1_Fake']:.4f}\n"
        f"• ROC-AUC  : {best['ROC_AUC']:.4f}\n"
        f"• Test N   : {best['Test_Samples']}"
    )
    ax_note.text(
        0.08,
        0.5,
        note_text,
        va="center",
        ha="left",
        fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#f1f5f9", edgecolor="#cbd5e1"),
    )

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], title: str, out_path: Path) -> None:
    """Plot overlaid ROC curves for all 5 models on the untouched test set."""
    colors = {
        "svm": "#2563eb",
        "logistic_regression": "#0d9488",
        "xgboost": "#ea580c",
        "random_forest": "#7c3aed",
        "decision_tree": "#dc2626",
    }
    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=300)
    for slug, display_name in MODEL_SPECS:
        fpr, tpr, auc_arr = roc_data[slug]
        ax.plot(fpr, tpr, lw=2.2, color=colors[slug], label=f"{display_name} (AUC = {auc_arr[0]:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1.2, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (Real News misclassified as Fake)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Fake News Recall)", fontsize=10.5, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison_bars(metrics_df: pd.DataFrame, title: str, out_path: Path) -> None:
    """Grouped bar chart of Accuracy, Precision, Recall, F1, and ROC-AUC."""
    metric_cols = ["Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "ROC_AUC"]
    metric_labels = ["Accuracy", "Precision (Fake)", "Recall (Fake)", "F1-Score (Fake)", "ROC-AUC"]
    palette = ["#1d4ed8", "#0d9488", "#d97706", "#7c3aed", "#dc2626"]

    df_plot = metrics_df.copy()
    df_plot["Short"] = df_plot["Model_Slug"].map(MODEL_SHORT)
    x = np.arange(len(df_plot))
    w = 0.16

    fig, ax = plt.subplots(figsize=(11.5, 5.6), dpi=300)
    for i, (col, label, color) in enumerate(zip(metric_cols, metric_labels, palette)):
        vals = df_plot[col].values
        bars = ax.bar(x + (i - 2) * w, vals, width=w, label=label, color=color)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["Short"], fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(raw_df: pd.DataFrame, deb_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Compare Experiment A (Raw OCR) vs Experiment B (Watermark-Scrubbed) on Test Set."""
    merged = raw_df[["Model", "Model_Slug", "Accuracy", "F1_Fake", "F1_Macro", "ROC_AUC"]].merge(
        deb_df[["Model_Slug", "Accuracy", "F1_Fake", "F1_Macro", "ROC_AUC"]],
        on="Model_Slug",
        suffixes=("_Raw", "_Debiased"),
    )
    merged["Delta_Accuracy"] = (merged["Accuracy_Debiased"] - merged["Accuracy_Raw"]).round(4)
    merged["Delta_F1_Macro"] = (merged["F1_Macro_Debiased"] - merged["F1_Macro_Raw"]).round(4)
    merged["Delta_ROC_AUC"] = (merged["ROC_AUC_Debiased"] - merged["ROC_AUC_Raw"]).round(4)
    merged = merged.sort_values("F1_Macro_Raw", ascending=False).reset_index(drop=True)
    merged.to_csv(RESULTS_DIR / "watermark_ablation_results.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), dpi=300)
    short_names = [MODEL_SHORT[s] for s in merged["Model_Slug"]]
    x = np.arange(len(short_names))
    w = 0.34

    for ax, metric_raw, metric_deb, label in [
        (axes[0], "F1_Macro_Raw", "F1_Macro_Debiased", "Macro F1-Score"),
        (axes[1], "ROC_AUC_Raw", "ROC_AUC_Debiased", "ROC-AUC (Fake = 1)"),
    ]:
        b1 = ax.bar(x - w / 2, merged[metric_raw], width=w, label="Exp A: Marathi-Only", color="#2563eb")
        b2 = ax.bar(x + w / 2, merged[metric_deb], width=w, label="Exp B: Marathi Watermarks Scrubbed", color="#0d9488")
        for b in list(b1) + list(b2):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=15, fontsize=9.5)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel(label, fontweight="bold")
        ax.set_title(f"{label}: Raw vs. Watermark-Scrubbed", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8.5, frameon=True)

    fig.suptitle("Source-Bias / Watermark Ablation on Held-Out Test Set", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return merged


def plot_top_terms(raw_terms_path: Path, deb_terms_path: Path, out_path: Path) -> None:
    """Plot top discriminative TF-IDF terms (Logistic Regression) for Raw vs Debiased."""
    font_name = pick_devanagari_font()
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), dpi=300)
    for ax, path, title in [
        (axes[0], raw_terms_path, "Exp A: Marathi-Only Top Terms (LogReg)"),
        (axes[1], deb_terms_path, "Exp B: Marathi Debiased Top Terms (LogReg)"),
    ]:
        df = pd.read_csv(path)
        lr = df[df["Model"] == "Logistic Regression"].copy()
        fake_top = lr[lr["Predicted_Class"] == "Fake News (1)"].head(10)
        real_top = lr[lr["Predicted_Class"] == "Real News (0)"].head(10)
        sub = pd.concat([real_top.iloc[::-1], fake_top.iloc[::-1]], ignore_index=True)
        colors = ["#2563eb" if w < 0 else "#dc2626" for w in sub["Weight"]]
        ax.barh(range(len(sub)), sub["Weight"], color=colors)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub["Term"], fontsize=9)
        ax.axvline(0, color="#334155", linewidth=0.9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Coefficient (<0 = Real News | >0 = Fake News)", fontsize=9)
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Interpretability: Most Discriminative Marathi-Only TF-IDF Features", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams["font.family"] = "DejaVu Sans"


def style_excel_sheet(ws: openpyxl.worksheet.worksheet.Worksheet) -> None:
    """Apply clean academic header styling and auto column widths."""
    header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10.5)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 24
    ws.freeze_panes = "A2"

    for col in ws.columns:
        col_letter = col[0].column_letter
        max_len = 10
        for cell in col[:100]:
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, min(48, len(val) + 3))
        ws.column_dimensions[col_letter].width = max_len


def build_research_excel(
    raw_test: pd.DataFrame,
    raw_cm: pd.DataFrame,
    deb_test: pd.DataFrame,
    ablation_df: pd.DataFrame,
) -> Path:
    """Build a presentation-ready multi-sheet Excel summary for the Ph.D. research guide."""
    out_xlsx = RESULTS_DIR / "research_summary.xlsx"
    overview_df = pd.DataFrame(
        [
            {"Item": "Project Title", "Details": "Marathi Fake News Detection from Images using OCR + TF-IDF + Traditional ML"},
            {"Item": "Models Evaluated", "Details": "SVM (Calibrated LinearSVC), Random Forest, Decision Tree, Logistic Regression, XGBoost"},
            {"Item": "Class Label Convention", "Details": "0 = Real News (REAL, Negative Class) | 1 = Fake News (FAKE, Positive Class)"},
            {"Item": "Unit of Splitting", "Details": "Article-level (each Fake subfolder concatenated into 1 document; each Real image = 1 document)"},
            {"Item": "Data Split Strategy", "Details": "Stratified 70% Train / 15% Validation / 15% Test (random_state=42)"},
            {"Item": "Anti-Leakage Design", "Details": "TF-IDF fit strictly inside each CV fold via scikit-learn Pipeline; Test set untouched until final evaluation"},
            {"Item": "Marathi NLP Detail", "Details": "Unicode NFC + Devanagari-safe tokenizer token_pattern=r'[^\\s]+' preserving vowel signs/matras"},
            {"Item": "Experiment A (Primary)", "Details": "Strictly Marathi/Devanagari-ONLY text (ALL English/Latin, URLs, digits & punctuation stripped; min 2 Marathi words)"},
            {"Item": "Experiment B (Ablation)", "Details": "Marathi-ONLY text with Marathi fact-check verdicts (खोटा/खोटी/खोटे/अफवा/भ्रामक/चुकीचे) & portal names (लोकमत/देशदूत/सार्वमत) removed"},
            {"Item": "Vocabulary Guarantee", "Details": "Automated assertion confirms 0 English/ASCII letters in every fitted TF-IDF vocabulary"},
            {"Item": "OCR Engine", "Details": "Tesseract v5.5 (mar+eng, LSTM oem=1, psm=3) with grayscale autocontrast preprocessing"},
            {"Item": "Original Datasets", "Details": "Data/Marathi_FakeNews_dataset/Media & Data/Marathi_RealNews_dataset/Media (read-only, untouched)"},
            {"Item": "Excel Files Note", "Details": "No original .xlsx files existed inside workspace; all derived Excel files are stored inside outputs/"},
        ]
    )

    sheets: List[Tuple[str, pd.DataFrame]] = [("Overview", overview_df)]
    if DATASET_AUDIT_CSV.exists():
        sheets.append(("Dataset_Audit", pd.read_csv(DATASET_AUDIT_CSV)))
    if SPLIT_SUMMARY_CSV.exists():
        sheets.append(("Split_Summary", pd.read_csv(SPLIT_SUMMARY_CSV)))
    raw_val_path = RESULTS_DIR / "validation_results.csv"
    if raw_val_path.exists():
        sheets.append(("ExpA_CV_Validation", pd.read_csv(raw_val_path)))
    sheets.append(("ExpA_Test_Results", raw_test))
    sheets.append(("ExpA_Confusion_Matrices", raw_cm))
    deb_val_path = RESULTS_DIR / "debiased_validation_results.csv"
    if deb_val_path.exists():
        sheets.append(("ExpB_CV_Validation", pd.read_csv(deb_val_path)))
    sheets.append(("ExpB_Test_Results", deb_test))
    sheets.append(("Ablation_Comparison", ablation_df))
    raw_terms_path = RESULTS_DIR / "top_tfidf_features.csv"
    if raw_terms_path.exists():
        sheets.append(("Top_Terms_Raw", pd.read_csv(raw_terms_path)))
    deb_terms_path = RESULTS_DIR / "debiased_top_tfidf_features.csv"
    if deb_terms_path.exists():
        sheets.append(("Top_Terms_Debiased", pd.read_csv(deb_terms_path)))

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for sheet_name, df in sheets:
            safe_df = df.copy()
            for col in safe_df.select_dtypes(include=["object", "string"]).columns:
                safe_df[col] = safe_df[col].map(sanitize_for_excel)
            safe_df.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    wb = openpyxl.load_workbook(out_xlsx)
    for ws in wb.worksheets:
        style_excel_sheet(ws)
    wb.save(out_xlsx)
    return out_xlsx


def main() -> None:
    ensure_directories()
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"{TEST_CSV} not found. Run prepare_splits.py first.")

    test_df = pd.read_csv(TEST_CSV, dtype={"article_id": str}, keep_default_na=False)
    test_df["label"] = test_df["label"].astype(int)
    test_df["has_valid_text_raw"] = test_df["has_valid_text_raw"].astype(int)
    test_df["has_valid_text_debiased"] = test_df["has_valid_text_debiased"].astype(int)

    # Experiment A: Primary (Marathi-Only)
    raw_test, raw_cm, raw_roc, _ = evaluate_experiment(
        experiment_name="Exp_A_Marathi_Only",
        text_col="clean_text_raw",
        valid_flag_col="has_valid_text_raw",
        test_df_full=test_df,
        models_dir=MODELS_DIR,
        prefix="",
    )

    # Experiment B: Marathi-Only Watermark-Scrubbed Ablation
    deb_test, deb_cm, deb_roc, _ = evaluate_experiment(
        experiment_name="Exp_B_Marathi_Debiased",
        text_col="clean_text_debiased",
        valid_flag_col="has_valid_text_debiased",
        test_df_full=test_df,
        models_dir=MODELS_DEBIASED_DIR,
        prefix="debiased_",
    )

    # Summary figures
    plot_all_cms_grid(
        raw_cm,
        raw_test,
        "Confusion Matrices — Untouched Test Set (Exp A: Marathi-Only, 0=Real, 1=Fake)",
        FIGURES_DIR / "all_confusion_matrices.png",
    )
    plot_all_cms_grid(
        deb_cm,
        deb_test,
        "Confusion Matrices — Untouched Test Set (Exp B: Marathi Debiased, 0=Real, 1=Fake)",
        FIGURES_DIR / "debiased_all_confusion_matrices.png",
    )
    plot_roc_curves(
        raw_roc,
        "ROC Curves — Untouched Test Set (Exp A: Marathi-Only Text)",
        FIGURES_DIR / "roc_curves.png",
    )
    plot_roc_curves(
        deb_roc,
        "ROC Curves — Untouched Test Set (Exp B: Marathi Debiased)",
        FIGURES_DIR / "debiased_roc_curves.png",
    )
    plot_metric_comparison_bars(
        raw_test,
        "Model Performance Comparison — Held-Out Test Set (Exp A: Marathi-Only Text)",
        FIGURES_DIR / "model_comparison_bars.png",
    )
    ablation_df = plot_ablation_comparison(
        raw_test,
        deb_test,
        FIGURES_DIR / "ablation_raw_vs_debiased.png",
    )
    plot_top_terms(
        RESULTS_DIR / "top_tfidf_features.csv",
        RESULTS_DIR / "debiased_top_tfidf_features.csv",
        FIGURES_DIR / "top_tfidf_terms.png",
    )

    summary_xlsx = build_research_excel(raw_test, raw_cm, deb_test, ablation_df)

    print("\n" + "=" * 78)
    print("FINAL HELD-OUT TEST SET RESULTS — EXPERIMENT A (Marathi-Only Text)")
    print("Class Convention: 0 = Real News | 1 = Fake News (positive class)")
    print("=" * 78)
    print(raw_test[["Model", "Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "F1_Macro", "ROC_AUC", "TN_Real_as_Real", "FP_Real_as_Fake", "FN_Fake_as_Real", "TP_Fake_as_Fake"]].to_string(index=False))

    print("\n" + "=" * 78)
    print("FINAL HELD-OUT TEST SET RESULTS — EXPERIMENT B (Marathi-Only Watermark-Scrubbed)")
    print("=" * 78)
    print(deb_test[["Model", "Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "F1_Macro", "ROC_AUC", "TN_Real_as_Real", "FP_Real_as_Fake", "FN_Fake_as_Real", "TP_Fake_as_Fake"]].to_string(index=False))

    print(f"\n[Evaluate] Saved formatted research workbook: {summary_xlsx}")
    print(f"[Evaluate] Saved figures in: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
