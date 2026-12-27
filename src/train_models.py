"""Train and tune 5 traditional ML models using leak-free TF-IDF Pipelines.

Models trained:
    1. Support Vector Machine (SVM)      - Calibrated LinearSVC (for ROC-AUC probabilities)
    2. Random Forest                     - RandomForestClassifier
    3. Decision Tree                     - DecisionTreeClassifier
    4. Logistic Regression               - LogisticRegression
    5. XGBoost                           - XGBClassifier

Anti-leakage guarantees:
    - Each model is wrapped in `sklearn.pipeline.Pipeline([("tfidf", TfidfVectorizer), ("clf", model)])`.
    - During 5-fold Stratified CV (`GridSearchCV`), TF-IDF is fit STRICTLY inside each
      training fold — never on the full dataset, validation set, or test set.
    - Model selection/tuning uses ONLY Train CV + Validation set.
    - The Test set (`outputs/splits/test.csv`) is NOT loaded or touched anywhere in this script.

Marathi / Devanagari NLP detail:
    - Uses `token_pattern=r"[^\\s]+"` on pre-cleaned text so Devanagari vowel signs / matras
      (e.g., ा, ि, ी, ु, ू, े, ं, ्) stay attached to their Marathi words instead of being
      incorrectly split by regex `\\b\\w+\\b`.

Runs TWO experiments for Ph.D. research rigor:
    - Experiment A (Primary): Raw OCR text (`clean_text_raw`)
    - Experiment B (Ablation): Watermark & fact-check stamp scrubbed (`clean_text_debiased`)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CV_FOLDS,
    LABEL_FAKE,
    LABEL_REAL,
    MODELS_DEBIASED_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TRAIN_CSV,
    VAL_CSV,
    ensure_directories,
)


MODEL_SPECS = [
    ("svm", "Support Vector Machine (SVM)"),
    ("random_forest", "Random Forest"),
    ("decision_tree", "Decision Tree"),
    ("logistic_regression", "Logistic Regression"),
    ("xgboost", "XGBoost"),
]


def build_tfidf() -> TfidfVectorizer:
    """Create a Devanagari-safe TF-IDF vectorizer (fit strictly inside Pipeline)."""
    return TfidfVectorizer(
        lowercase=False,  # ASCII already lowercased during cleaning; preserves Devanagari
        token_pattern=r"[^\s]+",  # Keeps Marathi words with combining matras intact
        sublinear_tf=True,
        max_features=25000,
        min_df=2,
        ngram_range=(1, 2),
    )


def get_model_pipelines_and_grids(scale_pos_weight: float) -> Dict[str, Tuple[Pipeline, Dict[str, List[Any]]]]:
    """Return Pipeline + compact, principled hyperparameter grids for all 5 models."""
    return {
        "svm": (
            Pipeline(
                [
                    ("tfidf", build_tfidf()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=LinearSVC(
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                                max_iter=5000,
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "clf__estimator__C": [0.25, 0.5, 1.0, 2.0],
            },
        ),
        "random_forest": (
            Pipeline(
                [
                    ("tfidf", build_tfidf()),
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "tfidf__max_features": [10000, 20000],
                "clf__n_estimators": [200, 350],
                "clf__max_depth": [25, None],
                "clf__min_samples_leaf": [1, 2],
            },
        ),
        "decision_tree": (
            Pipeline(
                [
                    ("tfidf", build_tfidf()),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "tfidf__max_features": [10000, 20000],
                "clf__max_depth": [15, 30, 50, None],
                "clf__min_samples_leaf": [1, 3, 5],
            },
        ),
        "logistic_regression": (
            Pipeline(
                [
                    ("tfidf", build_tfidf()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2000,
                            solver="liblinear",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "clf__C": [0.5, 1.0, 2.0, 5.0],
            },
        ),
        "xgboost": (
            Pipeline(
                [
                    ("tfidf", build_tfidf()),
                    (
                        "clf",
                        XGBClassifier(
                            objective="binary:logistic",
                            eval_metric="logloss",
                            scale_pos_weight=scale_pos_weight,
                            tree_method="hist",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "tfidf__max_features": [15000],
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [4, 6],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.8],
                "clf__colsample_bytree": [0.8],
            },
        ),
    }


def extract_top_tfidf_terms(
    lr_pipeline: Pipeline,
    svm_pipeline: Pipeline,
    top_k: int = 25,
) -> pd.DataFrame:
    """Extract top predictive TF-IDF terms for Fake (1) vs Real (0) from linear models."""
    rows: List[Dict[str, Any]] = []

    # Logistic Regression coefficients
    lr_vec = lr_pipeline.named_steps["tfidf"]
    lr_clf = lr_pipeline.named_steps["clf"]
    lr_features = np.array(lr_vec.get_feature_names_out())
    lr_coefs = lr_clf.coef_[0]

    for idx in np.argsort(lr_coefs)[-top_k:][::-1]:
        rows.append(
            {
                "Model": "Logistic Regression",
                "Predicted_Class": "Fake News (1)",
                "Term": str(lr_features[idx]),
                "Weight": round(float(lr_coefs[idx]), 4),
            }
        )
    for idx in np.argsort(lr_coefs)[:top_k]:
        rows.append(
            {
                "Model": "Logistic Regression",
                "Predicted_Class": "Real News (0)",
                "Term": str(lr_features[idx]),
                "Weight": round(float(lr_coefs[idx]), 4),
            }
        )

    # Calibrated LinearSVC mean coefficients across calibration folds
    svm_vec = svm_pipeline.named_steps["tfidf"]
    svm_cal = svm_pipeline.named_steps["clf"]
    svm_features = np.array(svm_vec.get_feature_names_out())
    coefs_list = [cc.estimator.coef_[0] for cc in svm_cal.calibrated_classifiers_]
    svm_coefs = np.mean(coefs_list, axis=0)

    for idx in np.argsort(svm_coefs)[-top_k:][::-1]:
        rows.append(
            {
                "Model": "Support Vector Machine (SVM)",
                "Predicted_Class": "Fake News (1)",
                "Term": str(svm_features[idx]),
                "Weight": round(float(svm_coefs[idx]), 4),
            }
        )
    for idx in np.argsort(svm_coefs)[:top_k]:
        rows.append(
            {
                "Model": "Support Vector Machine (SVM)",
                "Predicted_Class": "Real News (0)",
                "Term": str(svm_features[idx]),
                "Weight": round(float(svm_coefs[idx]), 4),
            }
        )

    return pd.DataFrame(rows)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute binary classification metrics (positive class = 1 = Fake News)."""
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision_Fake": round(float(precision_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "Recall_Fake": round(float(recall_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Fake": round(float(f1_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def run_experiment(
    experiment_name: str,
    text_col: str,
    valid_flag_col: str,
    train_df_full: pd.DataFrame,
    val_df_full: pd.DataFrame,
    out_models_dir: Path,
    results_prefix: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train, tune via 5-fold CV on Train only, and select/score on Validation."""
    print(f"\n{'=' * 72}")
    print(f"EXPERIMENT: {experiment_name} (column={text_col})")
    print(f"{'=' * 72}")

    train_df = train_df_full[train_df_full[valid_flag_col] == 1].copy().reset_index(drop=True)
    val_df = val_df_full[val_df_full[valid_flag_col] == 1].copy().reset_index(drop=True)

    X_train = train_df[text_col].astype(str).values
    y_train = train_df["label"].astype(int).values
    X_val = val_df[text_col].astype(str).values
    y_val = val_df["label"].astype(int).values

    n_real = int((y_train == LABEL_REAL).sum())
    n_fake = int((y_train == LABEL_FAKE).sum())
    scale_pos_weight = float(n_real / max(1, n_fake))
    print(
        f"Train articles: {len(train_df)} (Real={n_real}, Fake={n_fake}, scale_pos_weight={scale_pos_weight:.3f})"
    )
    print(
        f"Val articles  : {len(val_df)} (Real={(y_val == LABEL_REAL).sum()}, Fake={(y_val == LABEL_FAKE).sum()})"
    )
    print("Note: Test set is NOT touched during training, tuning, or validation.")

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    pipelines = get_model_pipelines_and_grids(scale_pos_weight)

    val_rows: List[Dict[str, Any]] = []
    cv_summary: Dict[str, Any] = {
        "experiment": experiment_name,
        "text_column": text_col,
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "cv_folds": CV_FOLDS,
        "scoring": "f1_macro",
        "models": {},
    }
    fitted_pipelines: Dict[str, Pipeline] = {}

    for slug, display_name in MODEL_SPECS:
        t0 = time.time()
        pipe, param_grid = pipelines[slug]
        print(f"\n[{display_name}] Running {CV_FOLDS}-fold Stratified CV (TF-IDF fit per fold)...")
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=skf,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        gs.fit(X_train, y_train)
        elapsed = time.time() - t0

        best_pipe: Pipeline = gs.best_estimator_
        fitted_pipelines[slug] = best_pipe

        # Evaluate on Validation split (used for model comparison / selection)
        y_val_pred = best_pipe.predict(X_val)
        y_val_prob = best_pipe.predict_proba(X_val)[:, 1]
        val_metrics = compute_metrics(y_val, y_val_pred, y_val_prob)

        # Save trained Pipeline (TF-IDF + Classifier bundled together)
        out_models_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_models_dir / f"{slug}.joblib"
        joblib.dump(best_pipe, model_path)

        vocab = best_pipe.named_steps["tfidf"].vocabulary_
        vocab_size = int(len(vocab))
        # Strict guarantee: ZERO English/ASCII letters in any fitted Marathi-only TF-IDF vocabulary
        ascii_terms = [tok for tok in vocab.keys() if any(ch.isascii() and ch.isalpha() for ch in tok)]
        assert len(ascii_terms) == 0, f"English/ASCII tokens leaked into Marathi-only TF-IDF: {ascii_terms[:10]}"
        row = {
            "Experiment": experiment_name,
            "Model": display_name,
            "Model_Slug": slug,
            "CV_Mean_F1_Macro": round(float(gs.best_score_), 4),
            "CV_Std_F1_Macro": round(float(gs.cv_results_["std_test_score"][gs.best_index_]), 4),
            "Val_Accuracy": val_metrics["Accuracy"],
            "Val_Precision_Fake": val_metrics["Precision_Fake"],
            "Val_Recall_Fake": val_metrics["Recall_Fake"],
            "Val_F1_Fake": val_metrics["F1_Fake"],
            "Val_F1_Macro": val_metrics["F1_Macro"],
            "Val_ROC_AUC": val_metrics["ROC_AUC"],
            "TFIDF_Vocab_Size": vocab_size,
            "Train_Time_Sec": round(elapsed, 2),
            "Best_Params": json.dumps(gs.best_params_),
        }
        val_rows.append(row)
        cv_summary["models"][slug] = {
            "display_name": display_name,
            "best_params": gs.best_params_,
            "cv_mean_f1_macro": row["CV_Mean_F1_Macro"],
            "cv_std_f1_macro": row["CV_Std_F1_Macro"],
            "tfidf_vocab_size": vocab_size,
            "train_time_sec": row["Train_Time_Sec"],
            "val_metrics": val_metrics,
        }

        print(
            f"  Best params : {gs.best_params_}\n"
            f"  CV F1-Macro : {row['CV_Mean_F1_Macro']:.4f} ± {row['CV_Std_F1_Macro']:.4f} | "
            f"Val Acc={val_metrics['Accuracy']:.4f}, Val F1(Fake)={val_metrics['F1_Fake']:.4f}, "
            f"Val AUC={val_metrics['ROC_AUC']:.4f} | Vocab={vocab_size} | Time={elapsed:.1f}s"
        )

    val_df_out = pd.DataFrame(val_rows).sort_values("Val_F1_Macro", ascending=False).reset_index(drop=True)
    val_df_out.to_csv(RESULTS_DIR / f"{results_prefix}validation_results.csv", index=False, encoding="utf-8-sig")

    with open(RESULTS_DIR / f"{results_prefix}cv_results.json", "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, ensure_ascii=False, indent=2)

    # Save top discriminative TF-IDF terms for interpretability
    top_terms_df = extract_top_tfidf_terms(
        fitted_pipelines["logistic_regression"],
        fitted_pipelines["svm"],
        top_k=25,
    )
    top_terms_df.to_csv(RESULTS_DIR / f"{results_prefix}top_tfidf_features.csv", index=False, encoding="utf-8-sig")

    return val_df_out, cv_summary


def main() -> None:
    ensure_directories()
    if not TRAIN_CSV.exists() or not VAL_CSV.exists():
        raise FileNotFoundError("Split CSVs missing. Run `python src/prepare_splits.py` first.")

    train_df = pd.read_csv(TRAIN_CSV, dtype={"article_id": str}, keep_default_na=False)
    val_df = pd.read_csv(VAL_CSV, dtype={"article_id": str}, keep_default_na=False)
    for df in (train_df, val_df):
        df["label"] = df["label"].astype(int)
        df["has_valid_text_raw"] = df["has_valid_text_raw"].astype(int)
        df["has_valid_text_debiased"] = df["has_valid_text_debiased"].astype(int)

    # Experiment A: Primary (Marathi/Devanagari-ONLY text, ALL English stripped)
    val_raw, _ = run_experiment(
        experiment_name="Exp_A_Marathi_Only",
        text_col="clean_text_raw",
        valid_flag_col="has_valid_text_raw",
        train_df_full=train_df,
        val_df_full=val_df,
        out_models_dir=MODELS_DIR,
        results_prefix="",
    )

    # Experiment B: Ablation (Marathi-ONLY + Marathi Watermark & Fact-Check Verdict Scrubbed)
    val_deb, _ = run_experiment(
        experiment_name="Exp_B_Marathi_Debiased",
        text_col="clean_text_debiased",
        valid_flag_col="has_valid_text_debiased",
        train_df_full=train_df,
        val_df_full=val_df,
        out_models_dir=MODELS_DEBIASED_DIR,
        results_prefix="debiased_",
    )

    print("\n" + "=" * 72)
    print("VALIDATION SUMMARY — EXPERIMENT A (Marathi-Only Text)")
    print("=" * 72)
    print(val_raw[["Model", "CV_Mean_F1_Macro", "Val_Accuracy", "Val_Precision_Fake", "Val_Recall_Fake", "Val_F1_Fake", "Val_ROC_AUC"]].to_string(index=False))

    print("\n" + "=" * 72)
    print("VALIDATION SUMMARY — EXPERIMENT B (Marathi-Only Watermark-Scrubbed)")
    print("=" * 72)
    print(val_deb[["Model", "CV_Mean_F1_Macro", "Val_Accuracy", "Val_Precision_Fake", "Val_Recall_Fake", "Val_F1_Fake", "Val_ROC_AUC"]].to_string(index=False))


if __name__ == "__main__":
    main()
