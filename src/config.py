"""Central configuration for the Marathi Fake News Detection pipeline.

Class label convention (used consistently across splits, models, metrics, and plots):
    0 = Real News (REAL, negative class)
    1 = Fake News (FAKE, positive class)
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project & Data Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
FAKE_MEDIA_DIR = DATA_DIR / "Marathi_FakeNews_dataset" / "Media"
REAL_MEDIA_DIR = DATA_DIR / "Marathi_RealNews_dataset" / "Media"

# Tesseract OCR paths
TESSERACT_CMD = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
TESSDATA_DIR = PROJECT_ROOT / "tessdata"

# Output directory hierarchy (all derived artifacts live here; Data/ stays read-only)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATASET_SUMMARY_DIR = OUTPUTS_DIR / "dataset_summary"
SPLITS_DIR = OUTPUTS_DIR / "splits"
FEATURES_DIR = OUTPUTS_DIR / "features"
MODELS_DIR = OUTPUTS_DIR / "models"
MODELS_DEBIASED_DIR = MODELS_DIR / "debiased"
RESULTS_DIR = OUTPUTS_DIR / "results"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Key derived files
OCR_PER_IMAGE_CSV = FEATURES_DIR / "ocr_per_image.csv"
ARTICLES_CSV = FEATURES_DIR / "articles_extracted.csv"
EMPTY_OCR_CSV = DATASET_SUMMARY_DIR / "empty_ocr_articles.csv"
DATASET_AUDIT_JSON = DATASET_SUMMARY_DIR / "dataset_audit.json"
DATASET_AUDIT_CSV = DATASET_SUMMARY_DIR / "dataset_audit_summary.csv"

TRAIN_CSV = SPLITS_DIR / "train.csv"
VAL_CSV = SPLITS_DIR / "val.csv"
TEST_CSV = SPLITS_DIR / "test.csv"
TRAIN_XLSX = SPLITS_DIR / "train.xlsx"
VAL_XLSX = SPLITS_DIR / "val.xlsx"
TEST_XLSX = SPLITS_DIR / "test.xlsx"
SPLIT_SUMMARY_CSV = SPLITS_DIR / "split_summary.csv"

# ---------------------------------------------------------------------------
# Label Convention & Reproducibility
# ---------------------------------------------------------------------------
LABEL_REAL = 0
LABEL_FAKE = 1
CLASS_LABELS = {
    LABEL_REAL: "Real News",
    LABEL_FAKE: "Fake News",
}
CLASS_SHORT_LABELS = {
    LABEL_REAL: "REAL",
    LABEL_FAKE: "FAKE",
}

RANDOM_STATE = 42

# Stratified split proportions (must sum to 1.0)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Cross-validation folds (applied strictly inside the training set)
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Image & OCR Settings
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
OCR_LANG = "mar+eng"
OCR_PSM = 3  # Fully automatic page segmentation (best for mixed news cards & screenshots)
OCR_OEM = 1  # LSTM neural net engine
MIN_IMAGE_DIM = 100  # Skip tiny icons/emojis (e.g., 72x72 PNG emojis in fake folders)
MAX_IMAGE_SIDE = 1200  # Cap large screenshots for speed without hurting OCR legibility
MIN_UPSCALE_WIDTH = 750  # Upscale small thumbnails for sharper Devanagari glyphs
MIN_MARATHI_WORDS = 2  # Require at least 2 Marathi/Devanagari words (drops 1-glyph OCR photo noise)
OCR_WORKERS = min(8, os.cpu_count() or 4)
OCR_TIMEOUT_SEC = 30
CHECKPOINT_EVERY = 250

# ---------------------------------------------------------------------------
# Marathi / Devanagari Stopwords (transparent curated set for optional use)
# ---------------------------------------------------------------------------
MARATHI_STOPWORDS = {
    "आहे", "आहेत", "आणि", "व", "किंवा", "पण", "परंतु", "म्हणून", "कारण",
    "की", "तर", "तरी", "जसे", "तसे", "असे", "या", "त्या", "हा", "ही", "हे",
    "तो", "ती", "ते", "त्यांनी", "त्याने", "तिने", "आम्ही", "आपण", "मी", "तुम्ही",
    "माझा", "माझी", "माझे", "त्याचा", "त्याची", "त्याचे", "याचा", "याची", "याचे",
    "होता", "होती", "होते", "होतो", "असून", "असल्याचे", "असलेले", "असलेला",
    "एक", "दोन", "सर्व", "काही", "खूप", "अधिक", "कमी", "येथे", "तेथे", "कोण",
    "काय", "कसे", "कधी", "कुठे", "कोणाचे", "मधून", "मध्ये", "साठी", "कडून",
    "द्वारे", "बरोबर", "विना", "वर", "खाली", "पुढे", "मागे", "जवळ", "नंतर",
    "आधी", "पर्यंत", "पासून", "बद्दल", "सुद्धा", "देखील", "हीच", "हाच", "तेच",
    "नाही", "नव्हता", "नव्हती", "नव्हते", "असेल", "असतात", "करून", "केले", "केला",
    "केली", "करणार", "करण्यात", "झाले", "झाला", "झाली", "होईल", "येते", "येतो",
    "जातो", "जाते", "गेले", "गेला", "गेली", "म्हटले", "सांगितले",
}

# Known Marathi source watermarks and fact-check verdict/stamp terms discovered during dataset audit.
# Used ONLY in Experiment B (Marathi-only watermark/verdict-scrubbed ablation) and leakage auditing.
MARATHI_WATERMARK_PATTERNS = [
    # Fact-check verdict/stamp terms heavily concentrated in Fake dataset
    r"विश्वास\s*न्यू[जझ़]?",
    r"फॅक्ट\s*चेक",
    r"फॅक्टचेक",
    r"खोटे",
    r"खोटं",
    r"खोटा",
    r"खोटी",
    r"खोट्या",
    r"अफवा",
    r"चुकीचे",
    r"चुकीचा",
    r"चुकीची",
    r"भ्रामक",
    r"निराधार",
    r"दिशाभूल",
    # News portal watermarks heavily concentrated in Real dataset
    r"लोकमत",
    r"देशदूत",
    r"सार्वमत",
    r"सकाळ",
    r"लोकसत्ता",
    r"पुढारी",
    r"शिल्पकार\s*विकासाचा",
]

# Legacy alias retained for raw OCR auditing (English + Marathi)
WATERMARK_PATTERNS = MARATHI_WATERMARK_PATTERNS + [
    r"\b[vy]ish[vw]as\s*news\b",
    r"\b[vy]ish[vw]as\b",
    r"\b[fp]act\s*check(?:ed)?\s*(?:by)?\b",
    r"\b[fp]act\s*check\b",
    r"\bfactcheck\b",
    r"\bfake\s*news\b",
    r"\bfake\b",
    r"\bmisleading\b",
    r"\baltered\b",
    r"\bfalse\b",
    r"\blokmat\.com\b",
    r"\blokmat\b",
    r"\bdeshdoot\.com\b",
    r"\bdeshdoot\s*times\b",
    r"\bdeshdoot\b",
    r"\bsarvamat\b",
    r"\bsakal\b",
    r"\besakal\b",
    r"\bloksatta\b",
    r"\bpudhari\b",
]


def ensure_directories() -> None:
    """Create all output directories if they do not exist."""
    for d in (
        DATASET_SUMMARY_DIR,
        SPLITS_DIR,
        FEATURES_DIR,
        MODELS_DIR,
        MODELS_DEBIASED_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
