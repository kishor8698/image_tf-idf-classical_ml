"""End-to-end orchestrator for the Marathi Fake News Detection pipeline.

Usage:
    venv\\Scripts\\python.exe src\\run_pipeline.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    ("1. Marathi OCR Feature Extraction", "src/extract_ocr.py"),
    ("2. Stratified 70/15/15 Article-Level Split", "src/prepare_splits.py"),
    ("3. Leak-Free TF-IDF + ML Training & Tuning (5 Models x 2 Experiments)", "src/train_models.py"),
    ("4. Untouched Test Evaluation, Confusion Matrices & Research Workbook", "src/evaluate_models.py"),
]


def main() -> None:
    t_total = time.time()
    for label, script_rel in STEPS:
        print(f"\n{'#' * 78}\n# {label}\n{'#' * 78}")
        script_path = PROJECT_ROOT / script_rel
        res = subprocess.run([sys.executable, str(script_path)], cwd=str(PROJECT_ROOT))
        if res.returncode != 0:
            raise SystemExit(f"Step failed ({script_rel}) with exit code {res.returncode}")

    print(f"\nAll pipeline steps completed successfully in {(time.time() - t_total) / 60:.2f} minutes!")


if __name__ == "__main__":
    main()
