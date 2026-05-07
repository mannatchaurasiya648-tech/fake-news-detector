"""
model.py
========
Handles model loading and prediction for the API.

This module acts as the interface between the trained ML model and the API.
It is loaded ONCE when the API starts, then reused for all predictions
(no disk reads per request → fast response times).
"""

import os
import logging
import joblib
import numpy as np
from typing import Optional

from app.preprocess import clean_text, extract_features

log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "fake_news_model.joblib")
INFO_PATH = os.path.join(MODELS_DIR, "fake_news_model_info.joblib")


# ── Global Model State ─────────────────────────────────────────────────────────
# Loaded once at startup, shared across all API requests
_pipeline = None
_model_info = None


def load_model() -> bool:
    """
    Load the trained pipeline from disk into memory.
    Called once when the FastAPI app starts (lifespan event).

    Returns:
        True if model loaded successfully, False otherwise.
    """
    global _pipeline, _model_info

    if not os.path.exists(MODEL_PATH):
        log.error(
            f"Model not found at {MODEL_PATH}. "
            "Run `python train/train.py` first to train the model."
        )
        return False

    try:
        log.info(f"Loading model from {MODEL_PATH}...")
        _pipeline = joblib.load(MODEL_PATH)

        if os.path.exists(INFO_PATH):
            _model_info = joblib.load(INFO_PATH)
            log.info(f"Model loaded. Labels: {_model_info.get('labels', 'unknown')}")
            log.info(f"Trained accuracy: {_model_info.get('accuracy', 'N/A')}")

        return True

    except Exception as e:
        log.error(f"Failed to load model: {e}")
        return False


def is_model_loaded() -> bool:
    """Check whether the model is ready for inference."""
    return _pipeline is not None


def get_model_info() -> dict:
    """Return metadata about the loaded model."""
    if _model_info:
        return _model_info
    return {"status": "Model info not available"}


# ── Confidence Explanation ─────────────────────────────────────────────────────

def _confidence_label(prob: float) -> str:
    """
    Convert a probability into a human-readable confidence description.
    Helps users understand HOW sure the model is, not just WHAT it predicts.
    """
    if prob >= 0.90:
        return "Very High"
    elif prob >= 0.75:
        return "High"
    elif prob >= 0.60:
        return "Moderate"
    elif prob >= 0.50:
        return "Low"
    else:
        return "Very Low"


def _generate_explanation(label: str, features: dict, probabilities: dict) -> str:
    """
    Generate a plain-English explanation of why the model made its prediction.
    Makes the system more transparent and useful for users.
    """
    explanations = []

    # Feature-based signals
    if features.get("trigger_count", 0) >= 2:
        explanations.append("contains multiple sensationalist trigger words")
    if features.get("caps_ratio", 0) > 0.3:
        explanations.append("has an unusually high ratio of capital letters")
    if features.get("exclamation_count", 0) >= 2:
        explanations.append("uses excessive exclamation marks")
    if features.get("caps_words", 0) >= 3:
        explanations.append("contains many fully-capitalized words (a common clickbait pattern)")
    if features.get("word_count", 100) < 10:
        explanations.append("is very short, limiting context for analysis")

    # Probability-based signals
    fake_prob = probabilities.get("FAKE", 0)
    real_prob = probabilities.get("REAL", 0)

    if label == "REAL" and real_prob > 0.8:
        explanations.append("uses neutral, measured language typical of credible reporting")
    if label == "FAKE" and fake_prob > 0.8:
        explanations.append("matches strong patterns of known fake news text")
    if label == "MISLEADING":
        explanations.append("shows mixed signals — neither clearly credible nor clearly fabricated")

    if not explanations:
        explanations.append("statistical patterns in the text match this category")

    return "The system flagged this because it " + ", and ".join(explanations) + "."


# ── Main Prediction Function ────────────────────────────────────────────────────

def predict(text: str) -> dict:
    """
    The core prediction function. Takes raw user input and returns a full result.

    Args:
        text: Raw news headline or article text from the user.

    Returns:
        Dictionary with:
          - label        : "FAKE", "REAL", or "MISLEADING"
          - confidence   : Float 0.0–1.0 (model's certainty)
          - confidence_label: "High", "Moderate", etc.
          - probabilities: Dict of all class probabilities
          - features     : Extracted text features
          - explanation  : Plain-English reason
          - clean_text   : The preprocessed text (for debugging)
          - error        : Error message if prediction fails

    Example:
        >>> result = predict("BREAKING: Obama admits born in Kenya!")
        >>> print(result["label"])    # "FAKE"
        >>> print(result["confidence"])  # 0.93
    """
    # ── Guard: Model must be loaded ──
    if not is_model_loaded():
        return {
            "error": "Model not loaded. Run `python train/train.py` first.",
            "label": None,
            "confidence": None,
        }

    # ── Guard: Input validation ──
    if not text or not text.strip():
        return {
            "error": "Please provide a non-empty text to analyze.",
            "label": None,
            "confidence": None,
        }

    if len(text.strip()) < 10:
        return {
            "error": "Text is too short to analyze reliably. Please provide more context.",
            "label": None,
            "confidence": None,
        }

    try:
        # ── Step 1: Extract handcrafted features (for explanation) ──
        features = extract_features(text)

        # ── Step 2: Clean the text ──
        cleaned = clean_text(text)

        if not cleaned.strip():
            return {
                "error": "After cleaning, the text has no meaningful content.",
                "label": None,
                "confidence": None,
            }

        # ── Step 3: Get prediction + probabilities ──
        label = _pipeline.predict([cleaned])[0]
        proba_array = _pipeline.predict_proba([cleaned])[0]
        classes = _pipeline.classes_

        # Build probability dictionary {label: prob}
        probabilities = {
            cls: round(float(prob), 4)
            for cls, prob in zip(classes, proba_array)
        }

        # Confidence = the probability of the winning class
        confidence = probabilities[label]

        # ── Step 4: Build response ──
        result = {
            "label": label,
            "confidence": confidence,
            "confidence_label": _confidence_label(confidence),
            "probabilities": probabilities,
            "features": features,
            "explanation": _generate_explanation(label, features, probabilities),
            "clean_text": cleaned,
            "error": None,
        }

        return result

    except Exception as e:
        log.error(f"Prediction error: {e}", exc_info=True)
        return {
            "error": f"Prediction failed: {str(e)}",
            "label": None,
            "confidence": None,
        }
