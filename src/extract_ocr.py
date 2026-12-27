"""Parallel Marathi + English OCR extraction from news article images.

Dataset structure handled:
- Fake news (label = 1): Data/Marathi_FakeNews_dataset/Media/<article_folder>/*
  All valid images inside one article folder are concatenated into ONE article document
  to prevent cross-image data leakage between train/validation/test splits.
- Real news (label = 0): Data/Marathi_RealNews_dataset/Media/<image_file>
  Each image represents one news article.

Features:
- Skips tiny emoji/icon images (< MIN_IMAGE_DIM) and records empty folders transparently.
- Pipes preprocessed grayscale PNG bytes directly to Tesseract via stdin/stdout for
  speed, thread safety, and clean Unicode handling on Windows.
- Checkpoints per-image OCR results to outputs/features/ocr_per_image.csv so long runs
  are fully resumable.
- Produces dataset audit summaries and a class/OCR coverage figure.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

# Allow running directly as `python src/extract_ocr.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ARTICLES_CSV,
    CHECKPOINT_EVERY,
    CLASS_LABELS,
    DATASET_AUDIT_CSV,
    DATASET_AUDIT_JSON,
    EMPTY_OCR_CSV,
    FAKE_MEDIA_DIR,
    FIGURES_DIR,
    LABEL_FAKE,
    LABEL_REAL,
    MAX_IMAGE_SIDE,
    MIN_IMAGE_DIM,
    MIN_MARATHI_WORDS,
    MIN_UPSCALE_WIDTH,
    OCR_LANG,
    OCR_OEM,
    OCR_PER_IMAGE_CSV,
    OCR_PSM,
    OCR_TIMEOUT_SEC,
    OCR_WORKERS,
    REAL_MEDIA_DIR,
    SUPPORTED_EXTENSIONS,
    TESSDATA_DIR,
    TESSERACT_CMD,
    ensure_directories,
)
from src.text_preprocessing import (
    clean_text,
    detect_watermark_hits,
    devanagari_char_ratio,
    normalize_unicode,
)


def verify_tesseract_setup() -> None:
    """Confirm Tesseract executable and Marathi+English traineddata are available."""
    if not TESSERACT_CMD.exists():
        raise FileNotFoundError(f"Tesseract executable not found at: {TESSERACT_CMD}")
    for lang in OCR_LANG.split("+"):
        traineddata = TESSDATA_DIR / f"{lang}.traineddata"
        if not traineddata.exists():
            raise FileNotFoundError(
                f"Missing Tesseract traineddata file: {traineddata}. "
                f"Ensure mar.traineddata and eng.traineddata are in {TESSDATA_DIR}."
            )


def discover_dataset(
    max_per_class: Optional[int] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Scan Fake and Real Media directories and return image tasks + empty fake folders."""
    tasks: List[Dict] = []
    empty_fake_folders: List[Dict] = []

    if not FAKE_MEDIA_DIR.exists():
        raise FileNotFoundError(f"Fake news Media folder not found: {FAKE_MEDIA_DIR}")
    if not REAL_MEDIA_DIR.exists():
        raise FileNotFoundError(f"Real news Media folder not found: {REAL_MEDIA_DIR}")

    # 1. Fake News: each subfolder is one article
    fake_dirs = sorted(p for p in FAKE_MEDIA_DIR.iterdir() if p.is_dir())
    if max_per_class is not None:
        fake_dirs = fake_dirs[:max_per_class]

    for folder in fake_dirs:
        article_id = f"FAKE_{folder.name}"
        img_files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not img_files:
            empty_fake_folders.append(
                {
                    "article_id": article_id,
                    "folder_name": folder.name,
                    "label": LABEL_FAKE,
                    "label_name": CLASS_LABELS[LABEL_FAKE],
                    "reason": "empty_folder",
                }
            )
            continue
        for img_path in img_files:
            tasks.append(
                {
                    "article_id": article_id,
                    "label": LABEL_FAKE,
                    "label_name": CLASS_LABELS[LABEL_FAKE],
                    "source_dataset": "Marathi_FakeNews_dataset",
                    "image_path": str(img_path),
                    "image_rel_path": str(img_path.relative_to(FAKE_MEDIA_DIR.parent.parent.parent)),
                }
            )

    # 2. Real News: each image is one article
    real_files = sorted(
        p for p in REAL_MEDIA_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if max_per_class is not None:
        real_files = real_files[:max_per_class]

    for img_path in real_files:
        article_id = f"REAL_{img_path.stem}"
        tasks.append(
            {
                "article_id": article_id,
                "label": LABEL_REAL,
                "label_name": CLASS_LABELS[LABEL_REAL],
                "source_dataset": "Marathi_RealNews_dataset",
                "image_path": str(img_path),
                "image_rel_path": str(img_path.relative_to(REAL_MEDIA_DIR.parent.parent.parent)),
            }
        )

    return tasks, empty_fake_folders


def preprocess_image_to_png_bytes(img_path: Path) -> Tuple[Optional[bytes], int, int, str]:
    """Open, validate, normalize, and encode image as grayscale PNG bytes for Tesseract."""
    try:
        with Image.open(img_path) as im:
            # Handle animated GIFs by taking first frame
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)
            w, h = im.size
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                return None, w, h, "skipped_tiny"

            # Flatten transparency onto white background so dark text stays readable
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                gray = bg.convert("L")
            else:
                gray = im.convert("L")

            # Gently upscale small thumbnails for clearer Devanagari matras
            gw, gh = gray.size
            if gw < MIN_UPSCALE_WIDTH:
                scale = min(2.0, MIN_UPSCALE_WIDTH / max(1, gw))
                gray = gray.resize((int(gw * scale), int(gh * scale)), Image.Resampling.BILINEAR)
            elif max(gw, gh) > MAX_IMAGE_SIDE:
                scale = MAX_IMAGE_SIDE / float(max(gw, gh))
                gray = gray.resize((int(gw * scale), int(gh * scale)), Image.Resampling.BILINEAR)

            gray = ImageOps.autocontrast(gray, cutoff=1)

            buf = io.BytesIO()
            gray.save(buf, format="BMP")
            return buf.getvalue(), w, h, "ok"
    except Exception as exc:
        return None, 0, 0, f"error_open:{type(exc).__name__}"


def run_ocr_single(task: Dict) -> Dict:
    """Run Tesseract OCR on a single image task and return a result dict."""
    img_path = Path(task["image_path"])
    png_bytes, w, h, status = preprocess_image_to_png_bytes(img_path)

    result = {
        "article_id": task["article_id"],
        "label": task["label"],
        "label_name": task["label_name"],
        "source_dataset": task["source_dataset"],
        "image_rel_path": task["image_rel_path"],
        "width": w,
        "height": h,
        "status": status,
        "raw_text": "",
        "error_detail": "",
    }

    if png_bytes is None:
        return result

    env = os.environ.copy()
    env["OMP_THREAD_LIMIT"] = "1"  # Prevent OpenMP oversubscription under parallel workers

    cmd = [
        str(TESSERACT_CMD),
        "stdin",
        "stdout",
        "--tessdata-dir",
        str(TESSDATA_DIR),
        "-l",
        OCR_LANG,
        "--oem",
        str(OCR_OEM),
        "--psm",
        str(OCR_PSM),
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=png_bytes,
            capture_output=True,
            timeout=OCR_TIMEOUT_SEC,
            env=env,
        )
        if proc.returncode == 0:
            raw = proc.stdout.decode("utf-8", errors="ignore")
            result["raw_text"] = normalize_unicode(raw).replace("\r\n", " ").replace("\n", " ").strip()
            result["status"] = "ok"
        else:
            result["status"] = "error_tesseract"
            result["error_detail"] = proc.stderr.decode("utf-8", errors="ignore")[:200]
    except subprocess.TimeoutExpired:
        result["status"] = "error_timeout"
        result["error_detail"] = f"timeout>{OCR_TIMEOUT_SEC}s"
    except Exception as exc:
        result["status"] = "error_exec"
        result["error_detail"] = str(exc)[:200]

    return result


def load_existing_cache(cache_path: Path) -> Dict[str, Dict]:
    """Load already-processed per-image OCR records for seamless resumption."""
    if not cache_path.exists():
        return {}
    df = pd.read_csv(cache_path, dtype={"article_id": str, "image_rel_path": str}, keep_default_na=False)
    cache: Dict[str, Dict] = {}
    for row in df.to_dict(orient="records"):
        cache[row["image_rel_path"]] = row
    return cache


def save_cache(records: List[Dict], cache_path: Path) -> None:
    """Persist per-image OCR records atomically."""
    df = pd.DataFrame(records)
    tmp_path = cache_path.with_suffix(".tmp.csv")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    tmp_path.replace(cache_path)


def aggregate_articles(
    per_image_df: pd.DataFrame,
    empty_fake_folders: List[Dict],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate OCR text of all images belonging to each article ID."""
    articles: List[Dict] = []

    for article_id, group in per_image_df.groupby("article_id", sort=True):
        first = group.iloc[0]
        raw_texts = [t for t in group["raw_text"].tolist() if isinstance(t, str) and t.strip()]
        combined_raw = " ".join(raw_texts).strip()

        cleaned_raw = clean_text(combined_raw, strip_watermarks=False, remove_stopwords=False)
        cleaned_debiased = clean_text(combined_raw, strip_watermarks=True, remove_stopwords=False)
        wm_hits = detect_watermark_hits(cleaned_raw)
        wc_raw = len(cleaned_raw.split()) if cleaned_raw else 0
        wc_deb = len(cleaned_debiased.split()) if cleaned_debiased else 0

        articles.append(
            {
                "article_id": article_id,
                "label": int(first["label"]),
                "label_name": first["label_name"],
                "source_dataset": first["source_dataset"],
                "num_images_total": int(len(group)),
                "num_images_ocrd": int((group["status"] == "ok").sum()),
                "num_images_skipped_tiny": int((group["status"] == "skipped_tiny").sum()),
                "num_images_error": int(group["status"].str.startswith("error_").sum()),
                "raw_text": combined_raw,
                "clean_text_raw": cleaned_raw,
                "clean_text_debiased": cleaned_debiased,
                "char_count_raw": len(cleaned_raw),
                "word_count_raw": wc_raw,
                "char_count_debiased": len(cleaned_debiased),
                "word_count_debiased": wc_deb,
                "orig_devanagari_ratio": devanagari_char_ratio(combined_raw),
                "devanagari_ratio": devanagari_char_ratio(cleaned_raw),
                "has_watermark_flag": int(len(wm_hits) > 0),
                "watermark_terms_found": "|".join(wm_hits[:20]),
                "has_valid_text_raw": int(wc_raw >= MIN_MARATHI_WORDS),
                "has_valid_text_debiased": int(wc_deb >= MIN_MARATHI_WORDS),
            }
        )

    articles_df = pd.DataFrame(articles).sort_values(["label", "article_id"]).reset_index(drop=True)

    # Record dropped / empty articles transparently for the research guide
    empty_from_ocr = articles_df[articles_df["has_valid_text_raw"] == 0][
        ["article_id", "label", "label_name", "source_dataset", "num_images_total", "num_images_skipped_tiny", "raw_text"]
    ].copy()
    empty_from_ocr["reason"] = "empty_or_insufficient_ocr_text"

    empty_folder_df = pd.DataFrame(empty_fake_folders)
    if not empty_folder_df.empty:
        empty_folder_df["source_dataset"] = "Marathi_FakeNews_dataset"
        empty_folder_df["num_images_total"] = 0
        empty_folder_df["num_images_skipped_tiny"] = 0
        empty_folder_df["raw_text"] = ""
        empty_folder_df = empty_folder_df[empty_from_ocr.columns]
        empty_all_df = pd.concat([empty_folder_df, empty_from_ocr], ignore_index=True)
    else:
        empty_all_df = empty_from_ocr

    return articles_df, empty_all_df


def save_dataset_audit(
    per_image_df: pd.DataFrame,
    articles_df: pd.DataFrame,
    empty_fake_folders: List[Dict],
) -> Dict:
    """Save comprehensive dataset & OCR quality audit (JSON + CSV) and distribution figure."""
    valid_df = articles_df[articles_df["has_valid_text_raw"] == 1]
    debiased_valid_df = articles_df[articles_df["has_valid_text_debiased"] == 1]

    def class_stats(df: pd.DataFrame, label_val: int) -> Dict:
        sub = df[df["label"] == label_val]
        if sub.empty:
            return {"count": 0}
        return {
            "count": int(len(sub)),
            "avg_words_raw": round(float(sub["word_count_raw"].mean()), 2),
            "median_words_raw": round(float(sub["word_count_raw"].median()), 2),
            "avg_devanagari_ratio": round(float(sub["devanagari_ratio"].mean()), 4),
            "pct_with_watermark_or_stamp": round(float(sub["has_watermark_flag"].mean() * 100), 2),
            "pct_with_devanagari": round(float((sub["devanagari_ratio"] > 0.1).mean() * 100), 2),
        }

    # Check top watermark terms per class
    watermark_breakdown: Dict[str, Dict[str, int]] = {"Real News": {}, "Fake News": {}}
    for _, row in articles_df.iterrows():
        if not row["watermark_terms_found"]:
            continue
        cls_name = row["label_name"]
        for term in str(row["watermark_terms_found"]).split("|"):
            if term:
                watermark_breakdown[cls_name][term] = watermark_breakdown[cls_name].get(term, 0) + 1

    top_wm = {
        cls_name: sorted(counts.items(), key=lambda x: x[1], reverse=True)[:15]
        for cls_name, counts in watermark_breakdown.items()
    }

    audit = {
        "class_convention": {"0": "Real News (REAL)", "1": "Fake News (FAKE)"},
        "text_scope": f"Marathi/Devanagari-ONLY (all English/Latin & digits stripped; min_words={MIN_MARATHI_WORDS})",
        "ocr_engine": f"Tesseract ({OCR_LANG}, oem={OCR_OEM}, psm={OCR_PSM})",
        "total_images_discovered": int(len(per_image_df)),
        "image_status_counts": {k: int(v) for k, v in per_image_df["status"].value_counts().to_dict().items()},
        "empty_fake_article_folders": int(len(empty_fake_folders)),
        "total_non_empty_articles": int(len(articles_df)),
        "valid_articles_raw_experiment": int(len(valid_df)),
        "valid_articles_debiased_experiment": int(len(debiased_valid_df)),
        "raw_valid_class_counts": {
            "Real News (0)": int((valid_df["label"] == LABEL_REAL).sum()),
            "Fake News (1)": int((valid_df["label"] == LABEL_FAKE).sum()),
        },
        "debiased_valid_class_counts": {
            "Real News (0)": int((debiased_valid_df["label"] == LABEL_REAL).sum()),
            "Fake News (1)": int((debiased_valid_df["label"] == LABEL_FAKE).sum()),
        },
        "per_class_stats_valid_raw": {
            "Real News (0)": class_stats(valid_df, LABEL_REAL),
            "Fake News (1)": class_stats(valid_df, LABEL_FAKE),
        },
        "top_watermark_or_stamp_terms": top_wm,
        "exact_duplicate_clean_texts_raw": int(valid_df["clean_text_raw"].duplicated().sum()),
    }

    with open(DATASET_AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    rows = [
        {"Metric": "Total images discovered", "Value": audit["total_images_discovered"]},
        {"Metric": "Images OCR succeeded (status=ok)", "Value": audit["image_status_counts"].get("ok", 0)},
        {"Metric": "Images skipped (tiny icon/emoji <100px)", "Value": audit["image_status_counts"].get("skipped_tiny", 0)},
        {"Metric": "Empty fake article folders", "Value": audit["empty_fake_article_folders"]},
        {"Metric": "Total non-empty articles", "Value": audit["total_non_empty_articles"]},
        {"Metric": "Valid articles (Exp A - Raw OCR)", "Value": audit["valid_articles_raw_experiment"]},
        {"Metric": "Valid Real News articles (label=0, Exp A)", "Value": audit["raw_valid_class_counts"]["Real News (0)"]},
        {"Metric": "Valid Fake News articles (label=1, Exp A)", "Value": audit["raw_valid_class_counts"]["Fake News (1)"]},
        {"Metric": "Valid articles (Exp B - Watermark-Scrubbed)", "Value": audit["valid_articles_debiased_experiment"]},
        {"Metric": "Valid Real News articles (label=0, Exp B)", "Value": audit["debiased_valid_class_counts"]["Real News (0)"]},
        {"Metric": "Valid Fake News articles (label=1, Exp B)", "Value": audit["debiased_valid_class_counts"]["Fake News (1)"]},
        {"Metric": "Real articles with watermark/stamp (%)", "Value": audit["per_class_stats_valid_raw"]["Real News (0)"].get("pct_with_watermark_or_stamp", 0)},
        {"Metric": "Fake articles with watermark/stamp (%)", "Value": audit["per_class_stats_valid_raw"]["Fake News (1)"].get("pct_with_watermark_or_stamp", 0)},
        {"Metric": "Real avg word count (Exp A)", "Value": audit["per_class_stats_valid_raw"]["Real News (0)"].get("avg_words_raw", 0)},
        {"Metric": "Fake avg word count (Exp A)", "Value": audit["per_class_stats_valid_raw"]["Fake News (1)"].get("avg_words_raw", 0)},
        {"Metric": "Real avg Devanagari ratio", "Value": audit["per_class_stats_valid_raw"]["Real News (0)"].get("avg_devanagari_ratio", 0)},
        {"Metric": "Fake avg Devanagari ratio", "Value": audit["per_class_stats_valid_raw"]["Fake News (1)"].get("avg_devanagari_ratio", 0)},
        {"Metric": "Duplicate cleaned texts (Exp A)", "Value": audit["exact_duplicate_clean_texts_raw"]},
    ]
    pd.DataFrame(rows).to_csv(DATASET_AUDIT_CSV, index=False, encoding="utf-8-sig")

    # Plot class & OCR coverage summary
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    labels_x = ["Real News (0)", "Fake News (1)"]
    non_empty_counts = [
        int((articles_df["label"] == LABEL_REAL).sum()),
        int((articles_df["label"] == LABEL_FAKE).sum()),
    ]
    valid_raw_counts = [
        audit["raw_valid_class_counts"]["Real News (0)"],
        audit["raw_valid_class_counts"]["Fake News (1)"],
    ]
    valid_deb_counts = [
        audit["debiased_valid_class_counts"]["Real News (0)"],
        audit["debiased_valid_class_counts"]["Fake News (1)"],
    ]

    x = range(len(labels_x))
    w = 0.25
    axes[0].bar([i - w for i in x], non_empty_counts, width=w, label="Non-empty articles", color="#64748b")
    axes[0].bar(x, valid_raw_counts, width=w, label="Valid Marathi-Only (Exp A)", color="#2563eb")
    axes[0].bar([i + w for i in x], valid_deb_counts, width=w, label="Debiased Marathi-Only (Exp B)", color="#0d9488")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels_x)
    axes[0].set_ylabel("Number of Articles")
    axes[0].set_title("Article Counts by Class & OCR Stage")
    axes[0].legend(fontsize=8)
    for i, vals in enumerate(zip(non_empty_counts, valid_raw_counts, valid_deb_counts)):
        axes[0].text(i - w, vals[0] + 40, str(vals[0]), ha="center", va="bottom", fontsize=7)
        axes[0].text(i, vals[1] + 40, str(vals[1]), ha="center", va="bottom", fontsize=7)
        axes[0].text(i + w, vals[2] + 40, str(vals[2]), ha="center", va="bottom", fontsize=7)

    wm_pcts = [
        audit["per_class_stats_valid_raw"]["Real News (0)"].get("pct_with_watermark_or_stamp", 0),
        audit["per_class_stats_valid_raw"]["Fake News (1)"].get("pct_with_watermark_or_stamp", 0),
    ]
    deva_pcts = [
        audit["per_class_stats_valid_raw"]["Real News (0)"].get("pct_with_devanagari", 0),
        audit["per_class_stats_valid_raw"]["Fake News (1)"].get("pct_with_devanagari", 0),
    ]
    w2 = 0.32
    axes[1].bar([i - w2 / 2 for i in x], wm_pcts, width=w2, label="Contains watermark/stamp (%)", color="#dc2626")
    axes[1].bar([i + w2 / 2 for i in x], deva_pcts, width=w2, label="Contains >10% Devanagari (%)", color="#7c3aed")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels_x)
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Percentage of Valid Articles (%)")
    axes[1].set_title("Leakage Risk & Script Coverage Audit")
    axes[1].legend(fontsize=8)
    for i, (wp, dp) in enumerate(zip(wm_pcts, deva_pcts)):
        axes[1].text(i - w2 / 2, wp + 2, f"{wp:.1f}%", ha="center", va="bottom", fontsize=8)
        axes[1].text(i + w2 / 2, dp + 2, f"{dp:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Marathi-Only Fake News Dataset — OCR & Source-Bias Audit", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Marathi+English OCR text from news images.")
    parser.add_argument("--workers", type=int, default=OCR_WORKERS, help="Parallel Tesseract worker threads.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional limit for quick smoke tests.")
    parser.add_argument("--force", action="store_true", help="Ignore existing OCR cache and re-run everything.")
    args = parser.parse_args()

    ensure_directories()
    verify_tesseract_setup()

    t0 = time.time()
    print(f"[OCR] Discovering images in:\n  Fake: {FAKE_MEDIA_DIR}\n  Real: {REAL_MEDIA_DIR}")
    tasks, empty_fake_folders = discover_dataset(max_per_class=args.max_per_class)
    print(f"[OCR] Discovered {len(tasks)} image files ({len(empty_fake_folders)} empty fake article folders).")

    cache = {} if args.force else load_existing_cache(OCR_PER_IMAGE_CSV)
    pending = [t for t in tasks if t["image_rel_path"] not in cache]
    print(f"[OCR] Cached: {len(tasks) - len(pending)} | Pending: {len(pending)} | Workers: {args.workers}")

    if pending:
        new_count = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_ocr_single, t) for t in pending]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting Marathi OCR", unit="img"):
                rec = fut.result()
                cache[rec["image_rel_path"]] = rec
                new_count += 1
                if new_count % CHECKPOINT_EVERY == 0:
                    save_cache(list(cache.values()), OCR_PER_IMAGE_CSV)
        save_cache(list(cache.values()), OCR_PER_IMAGE_CSV)
    else:
        print("[OCR] All images already cached; skipping Tesseract execution.")

    # Restrict strictly to currently discovered tasks (in case --max-per-class was used)
    task_keys = {t["image_rel_path"] for t in tasks}
    active_records = [cache[k] for k in sorted(task_keys) if k in cache]
    per_image_df = pd.DataFrame(active_records)

    articles_df, empty_all_df = aggregate_articles(per_image_df, empty_fake_folders)
    articles_df.to_csv(ARTICLES_CSV, index=False, encoding="utf-8-sig")
    empty_all_df.to_csv(EMPTY_OCR_CSV, index=False, encoding="utf-8-sig")

    audit = save_dataset_audit(per_image_df, articles_df, empty_fake_folders)
    elapsed = time.time() - t0
    print(f"\n[OCR] Completed in {elapsed / 60:.2f} min.")
    print(f"  Per-image cache : {OCR_PER_IMAGE_CSV}")
    print(f"  Articles table  : {ARTICLES_CSV}")
    print(f"  Audit summary   : {DATASET_AUDIT_CSV}")
    print(f"  Valid articles (Exp A - Raw)     : {audit['valid_articles_raw_experiment']} {audit['raw_valid_class_counts']}")
    print(f"  Valid articles (Exp B - Debiased): {audit['valid_articles_debiased_experiment']} {audit['debiased_valid_class_counts']}")
    print(f"  Watermark/stamp hit rates (Exp A): Real={audit['per_class_stats_valid_raw']['Real News (0)'].get('pct_with_watermark_or_stamp', 0)}% | Fake={audit['per_class_stats_valid_raw']['Fake News (1)'].get('pct_with_watermark_or_stamp', 0)}%")


if __name__ == "__main__":
    main()
