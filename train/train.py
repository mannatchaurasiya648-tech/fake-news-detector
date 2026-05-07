"""
train.py
========
Trains the Fake News Detection model and saves it for use by the API.

APPROACH: TF-IDF + Logistic Regression (Option A — Simple & Effective)
-----------------------------------------------------------------------
Why start here?
  - Trains in seconds (not hours like BERT)
  - Achieves 90–95% accuracy on standard fake news datasets
  - No GPU required
  - Easy to debug and understand
  - Perfect for a portfolio/viva demo

UPGRADE PATH → See README.md for BERT fine-tuning (Option B)

USAGE:
  python train/train.py --data_path data/news.csv --label_col label --text_col text

EXPECTED CSV FORMAT:
  text                          | label
  "Scientists discover..."      | REAL
  "SHOCKING: Obama admits..."   | FAKE
"""

import os
import sys
import argparse
import logging
import warnings

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from sklearn.preprocessing import LabelEncoder

# Add parent directory to path so we can import from app/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.preprocess import clean_text

# ── Logging Setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_dataset(path: str, text_col: str, label_col: str) -> pd.DataFrame:
    """
    Load and validate a CSV dataset.

    Supports the following public datasets (see README for download links):
      1. LIAR dataset        — 6 labels (merged to FAKE/REAL)
      2. FakeNewsNet         — FAKE / REAL
      3. Kaggle Fake News    — label 0 (REAL) / label 1 (FAKE)
    """
    log.info(f"Loading dataset from: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in (".tsv", ".txt"):
        df = pd.read_csv(path, sep="\t")
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    log.info(f"Raw dataset shape: {df.shape}")

    # Validate columns
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found. Available: {list(df.columns)}")
    if label_col not in df.columns:
        raise ValueError(f"Column '{label_col}' not found. Available: {list(df.columns)}")

    # Keep only relevant columns
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})

    # Drop nulls
    before = len(df)
    df = df.dropna(subset=["text", "label"])
    after = len(df)
    if before != after:
        log.warning(f"Dropped {before - after} rows with missing values.")

    return df


def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize varied label formats into FAKE / REAL / MISLEADING.

    Handles:
      - Kaggle: 0 → REAL, 1 → FAKE
      - LIAR: 'true','mostly-true','half-true' → REAL
              'barely-true','false','pants-fire' → FAKE
      - Raw strings: 'fake','real','FALSE','TRUE'
    """
    label_map = {
        # Numeric
        "0": "REAL", "1": "FAKE",
        0: "REAL", 1: "FAKE",
        # String variants
        "fake": "FAKE", "false": "FAKE", "pants-fire": "FAKE", "barely-true": "FAKE",
        "real": "REAL", "true": "REAL", "mostly-true": "REAL",
        "half-true": "MISLEADING",
        # Already normalized
        "FAKE": "FAKE", "REAL": "REAL", "MISLEADING": "MISLEADING",
    }

    df = df.copy()
    df["label"] = df["label"].map(lambda x: label_map.get(str(x).strip().lower(), str(x).upper()))

    # Remove any unmapped labels
    valid = {"FAKE", "REAL", "MISLEADING"}
    before = len(df)
    df = df[df["label"].isin(valid)]
    if len(df) < before:
        log.warning(f"Removed {before - len(df)} rows with unrecognized labels.")

    log.info(f"Label distribution:\n{df['label'].value_counts().to_string()}")
    return df


def preprocess_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning pipeline to all texts."""
    log.info("Preprocessing texts (this may take a moment)...")
    df = df.copy()
    df["clean_text"] = df["text"].apply(clean_text)

    # Drop empty cleaned texts
    df = df[df["clean_text"].str.strip().astype(bool)]
    log.info(f"After preprocessing: {len(df)} samples remain.")
    return df


# ── Model Building ─────────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    """
    Construct the sklearn Pipeline: TF-IDF → Logistic Regression.

    TfidfVectorizer Parameters Explained:
      ngram_range=(1,2) → uses single words AND word pairs (bigrams)
                          "not good" is more meaningful than "not" + "good" separately
      max_features      → cap vocabulary to top N most important terms
      sublinear_tf      → apply log normalization to term frequencies
      min_df=2          → ignore terms appearing in fewer than 2 docs (noise reduction)

    LogisticRegression Parameters Explained:
      C=1.0             → regularization strength (higher = less regularization)
      max_iter=1000     → enough iterations to converge on larger datasets
      class_weight='balanced' → handles class imbalance automatically
    """
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),       # Unigrams + bigrams
            max_features=50_000,       # Top 50k features
            sublinear_tf=True,         # Log normalization
            min_df=2,                  # Minimum document frequency
            strip_accents="unicode",   # Handle accented characters
            analyzer="word",
        )),
        ("clf", LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",   # Handle imbalanced datasets
            # multi_class is auto-detected in sklearn >= 1.3 (multinomial for 3+ classes)
            n_jobs=-1,                 # Use all CPU cores
        )),
    ])
    return pipeline


# ── Training & Evaluation ──────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame, model_name: str = "fake_news_model") -> dict:
    """
    Full training workflow:
      1. Split data (80% train / 20% test)
      2. Build pipeline
      3. Train
      4. Evaluate (accuracy, classification report, confusion matrix)
      5. Cross-validate
      6. Save model
    """
    X = df["clean_text"].values
    y = df["label"].values

    # ── Train/Test Split ──
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    log.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Build & Train ──
    pipeline = build_pipeline()
    log.info("Training model...")
    pipeline.fit(X_train, y_train)

    # ── Evaluate ──
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    log.info(f"\n{'='*50}")
    log.info(f"  ACCURACY: {acc:.4f} ({acc*100:.2f}%)")
    log.info(f"{'='*50}")
    log.info("\nClassification Report:")
    log.info("\n" + classification_report(y_test, y_pred))
    log.info("\nConfusion Matrix:")
    log.info("\n" + str(confusion_matrix(y_test, y_pred)))

    # ── Cross-Validation (5-fold) ──
    log.info("Running 5-fold cross-validation...")
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy", n_jobs=-1)
    log.info(f"CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Save Model ──
    model_path = os.path.join(MODELS_DIR, f"{model_name}.joblib")
    joblib.dump(pipeline, model_path)
    log.info(f"\nModel saved to: {model_path}")

    # ── Save label info ──
    label_info = {
        "labels": sorted(np.unique(y).tolist()),
        "accuracy": round(acc, 4),
        "cv_mean": round(cv_scores.mean(), 4),
        "cv_std": round(cv_scores.std(), 4),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    info_path = os.path.join(MODELS_DIR, f"{model_name}_info.joblib")
    joblib.dump(label_info, info_path)

    return label_info


# ── Demo Dataset (for testing without real data) ────────────────────────────

def create_demo_dataset() -> pd.DataFrame:
    """
    Create a small demo dataset for testing the pipeline end-to-end.
    In production, replace this with a real dataset (see README).

    WARNING: This demo data is too small for a real model.
             Use it only to verify the pipeline runs correctly.
    """
    log.warning("Using DEMO dataset — accuracy will be low. Use a real dataset for production!")

    fake_samples = [
        ("SHOCKING: Scientists PROVE vaccines cause autism in 100% of cases!!!", "FAKE"),
        ("Obama admits he was born in Kenya in secret tape", "FAKE"),
        ("BREAKING: Earth is flat, NASA admits decades of lies", "FAKE"),
        ("Secret cure for cancer being hidden by Big Pharma – share before deleted!", "FAKE"),
        ("5G towers CONFIRMED to spread COVID-19 – wake up people!!!", "FAKE"),
        ("EXPOSED: Mainstream media covering up alien invasion in Area 51", "FAKE"),
        ("Hillary Clinton runs a secret pizza restaurant child trafficking ring", "FAKE"),
        ("Bill Gates microchips found in COVID vaccines by doctors", "FAKE"),
        ("BOMBSHELL: Election stolen with voting machines controlled by Soros", "FAKE"),
        ("Scientists baffled as sun sets in the east — world governments panic", "FAKE"),
    ]

    real_samples = [
        ("Federal Reserve raises interest rates by 25 basis points amid inflation concerns", "REAL"),
        ("NASA's James Webb Telescope captures new images of distant galaxies", "REAL"),
        ("Scientists develop new malaria vaccine with 77% efficacy in clinical trials", "REAL"),
        ("Global temperatures rose 1.1 degrees above pre-industrial levels in 2023", "REAL"),
        ("Apple reports quarterly earnings of $90 billion, beating analyst estimates", "REAL"),
        ("WHO declares end of COVID-19 as global health emergency", "REAL"),
        ("New study links ultra-processed food consumption to increased cancer risk", "REAL"),
        ("Congress passes bipartisan infrastructure bill allocating $1.2 trillion", "REAL"),
        ("SpaceX successfully lands reusable rocket for 200th time", "REAL"),
        ("Oxford researchers publish findings on long-term effects of sleep deprivation", "REAL"),
    ]

    misleading_samples = [
        ("Studies show coffee may have some health benefits for certain populations", "MISLEADING"),
        ("Some experts question the effectiveness of masks in outdoor settings", "MISLEADING"),
        ("New data shows crime rates slightly higher than previous year in some cities", "MISLEADING"),
        ("A few scientists disagree with mainstream climate change projections", "MISLEADING"),
        ("Report finds social media use correlated with anxiety in some teens", "MISLEADING"),
    ]

    all_samples = fake_samples + real_samples + misleading_samples
    df = pd.DataFrame(all_samples, columns=["text", "label"])
    return df


# ── CLI Entry Point ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train the Fake News Detection model")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to CSV dataset. If not provided, uses demo data.")
    parser.add_argument("--text_col", type=str, default="text",
                        help="Column name containing the news text.")
    parser.add_argument("--label_col", type=str, default="label",
                        help="Column name containing the labels.")
    parser.add_argument("--model_name", type=str, default="fake_news_model",
                        help="Name for the saved model file (no extension).")
    return parser.parse_args()


def main():
    args = parse_args()

    log.info("=" * 60)
    log.info("  FAKE NEWS DETECTOR — Model Training")
    log.info("=" * 60)

    # 1. Load data
    if args.data_path and os.path.exists(args.data_path):
        df = load_dataset(args.data_path, args.text_col, args.label_col)
    else:
        if args.data_path:
            log.warning(f"File not found: {args.data_path}. Using demo dataset.")
        df = create_demo_dataset()

    # 2. Normalize labels
    df = normalize_labels(df)

    # 3. Preprocess text
    df = preprocess_texts(df)

    # 4. Train & evaluate
    info = train_and_evaluate(df, model_name=args.model_name)

    log.info("\n✅ Training complete!")
    log.info(f"   Model: models/{args.model_name}.joblib")
    log.info(f"   Labels: {info['labels']}")
    log.info(f"   Accuracy: {info['accuracy'] * 100:.1f}%")
    log.info("\nNext step: run the API with `uvicorn app.main:app --reload`")


if __name__ == "__main__":
    main()
