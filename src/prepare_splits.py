"""Create leak-free, stratified 70% Train / 15% Validation / 15% Test splits.

All splitting happens at the ARTICLE level (one row per Fake folder or Real image)
so images belonging to the same Fake news article can NEVER span across splits.

Class label convention:
    0 = Real News (REAL)
    1 = Fake News (FAKE)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ARTICLES_CSV,
    CLASS_LABELS,
    LABEL_FAKE,
    LABEL_REAL,
    RANDOM_STATE,
    SPLIT_SUMMARY_CSV,
    TEST_CSV,
    TEST_RATIO,
    TEST_XLSX,
    TRAIN_CSV,
    TRAIN_RATIO,
    TRAIN_XLSX,
    VAL_CSV,
    VAL_RATIO,
    VAL_XLSX,
    ensure_directories,
)
from src.text_preprocessing import sanitize_for_excel


def export_split_excel(df: pd.DataFrame, path: Path) -> None:
    """Save a split DataFrame to Excel safely (sanitizing OCR control chars)."""
    safe_df = df.copy()
    for col in safe_df.select_dtypes(include=["object", "string"]).columns:
        safe_df[col] = safe_df[col].map(sanitize_for_excel)
    # Truncate extremely long raw_text only if exceeding Excel's 32,767 char cell limit
    for col in ("raw_text", "clean_text_raw", "clean_text_debiased"):
        if col in safe_df.columns:
            safe_df[col] = safe_df[col].astype(str).str.slice(0, 32000)
    safe_df.to_excel(path, index=False, engine="openpyxl")


def main() -> None:
    ensure_directories()
    if not ARTICLES_CSV.exists():
        raise FileNotFoundError(
            f"{ARTICLES_CSV} not found. Run `python src/extract_ocr.py` first."
        )

    assert abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) < 1e-9, "Split ratios must sum to 1.0"

    articles_df = pd.read_csv(
        ARTICLES_CSV,
        dtype={"article_id": str},
        keep_default_na=False,
    )
    articles_df["label"] = articles_df["label"].astype(int)
    articles_df["has_valid_text_raw"] = articles_df["has_valid_text_raw"].astype(int)
    articles_df["has_valid_text_debiased"] = articles_df["has_valid_text_debiased"].astype(int)

    # Filter to articles with usable extracted text (Experiment A primary dataset)
    valid_df = articles_df[articles_df["has_valid_text_raw"] == 1].copy().reset_index(drop=True)
    if valid_df.empty:
        raise RuntimeError("No valid OCR articles found to split.")

    # Step 1: 70% Train vs 30% Temp (stratified on class label)
    temp_ratio = VAL_RATIO + TEST_RATIO
    train_df, temp_df = train_test_split(
        valid_df,
        test_size=temp_ratio,
        stratify=valid_df["label"],
        random_state=RANDOM_STATE,
    )

    # Step 2: Split 30% Temp equally into 15% Validation and 15% Test (stratified)
    val_share_of_temp = TEST_RATIO / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=val_share_of_temp,
        stratify=temp_df["label"],
        random_state=RANDOM_STATE,
    )

    train_df = train_df.sort_values(["label", "article_id"]).reset_index(drop=True)
    val_df = val_df.sort_values(["label", "article_id"]).reset_index(drop=True)
    test_df = test_df.sort_values(["label", "article_id"]).reset_index(drop=True)

    # Strict zero-overlap verification
    s_train, s_val, s_test = set(train_df["article_id"]), set(val_df["article_id"]), set(test_df["article_id"])
    assert len(s_train & s_val) == 0, "Leakage detected: Train and Val share article_ids!"
    assert len(s_train & s_test) == 0, "Leakage detected: Train and Test share article_ids!"
    assert len(s_val & s_test) == 0, "Leakage detected: Val and Test share article_ids!"
    assert len(s_train) + len(s_val) + len(s_test) == len(valid_df), "Row count mismatch after split!"

    # Add explicit split tag column
    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    # Save CSVs (UTF-8 with BOM so Excel opens Marathi Devanagari cleanly)
    train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8-sig")
    val_df.to_csv(VAL_CSV, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_CSV, index=False, encoding="utf-8-sig")

    # Save Excel copies for convenient viewing with research guide
    export_split_excel(train_df, TRAIN_XLSX)
    export_split_excel(val_df, VAL_XLSX)
    export_split_excel(test_df, TEST_XLSX)

    # Build split balance summary table
    summary_rows = []
    total_n = len(valid_df)
    for name, df in [("Train (70%)", train_df), ("Validation (15%)", val_df), ("Test (15%)", test_df), ("Total", valid_df)]:
        n = len(df)
        n_real = int((df["label"] == LABEL_REAL).sum())
        n_fake = int((df["label"] == LABEL_FAKE).sum())
        n_debiased = int((df["has_valid_text_debiased"] == 1).sum())
        summary_rows.append(
            {
                "Split": name,
                "Total_Articles": n,
                "Pct_of_Dataset": round(100.0 * n / total_n, 2),
                "Real_News_0": n_real,
                "Real_Pct": round(100.0 * n_real / n, 2),
                "Fake_News_1": n_fake,
                "Fake_Pct": round(100.0 * n_fake / n, 2),
                "Valid_in_Debiased_Ablation": n_debiased,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SPLIT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("[Splits] Stratified article-level splits created successfully!")
    print(f"  Class convention: 0 = {CLASS_LABELS[LABEL_REAL]} | 1 = {CLASS_LABELS[LABEL_FAKE]}")
    print(f"  Random state    : {RANDOM_STATE}")
    print(summary_df.to_string(index=False))
    print(f"\n  Saved CSVs : {TRAIN_CSV.name}, {VAL_CSV.name}, {TEST_CSV.name}")
    print(f"  Saved XLSX : {TRAIN_XLSX.name}, {VAL_XLSX.name}, {TEST_XLSX.name}")


if __name__ == "__main__":
    main()
