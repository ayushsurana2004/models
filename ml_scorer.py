"""
ML Scoring Layer — KNN + LinearSVC + TF-IDF
=============================================
This module provides a machine learning layer that sits ON TOP of the
rule-based scorer. It becomes useful once you have labeled FTIR data.

Workflow:
  Phase 1 (0 labeled rows)   → Use rule-based scorer only (scorer.py)
  Phase 2 (50+ labeled rows) → Train KNN / SVM per parameter, blend with rules
  Phase 3 (200+ labeled rows)→ Trust ML more, use rules as feature inputs only

Models used:
  - TfidfVectorizer with char_wb n-grams (handles typos, transliterated Hindi)
  - KNeighborsClassifier  → good for small data, intuitive "find similar reports"
  - LinearSVC             → excellent for text, scales well, fast
  - VotingClassifier      → blend KNN + SVM for robust prediction

Label schema (per parameter):
  "good"    → full marks range   (e.g. 16-20 for Subject)
  "partial" → medium marks range (e.g. 8-15 for Subject)
  "poor"    → low marks range    (e.g. 0-7 for Subject)

Score mapping:
  "good"    → 90% of max
  "partial" → 60% of max
  "poor"    → 25% of max
"""

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

LABEL_MAP = {
    "good":    0.90,   # multiplier of max score
    "partial": 0.60,
    "poor":    0.25,
}

PARAM_CONFIG = {
    "subject":   {"max": 20, "good_min": 16, "partial_min": 8},
    "complaint": {"max": 25, "good_min": 20, "partial_min": 12},
    "diagnosis": {"max": 25, "good_min": 20, "partial_min": 12},
    "repair":    {"max": 20, "good_min": 16, "partial_min": 8},
}


def score_to_label(score: int, param: str) -> str:
    cfg = PARAM_CONFIG[param]
    if score >= cfg["good_min"]:
        return "good"
    elif score >= cfg["partial_min"]:
        return "partial"
    return "poor"


def label_to_score(label: str, param: str) -> int:
    cfg = PARAM_CONFIG[param]
    return int(cfg["max"] * LABEL_MAP[label])


# ── Build TF-IDF + Classifier Pipeline ───────────────────────────────────────

def build_pipeline(clf_type: str = "svm") -> Pipeline:
    """
    Build a text classification pipeline.

    clf_type options:
      'knn' : KNeighborsClassifier (intuitive, good for small data)
      'svm' : LinearSVC            (strong, fast, good for text)
      'both': VotingClassifier     (blend of KNN + SVM)
    """
    tfidf = TfidfVectorizer(
        analyzer='char_wb',      # character n-grams — handles typos, Hindi words
        ngram_range=(3, 5),      # trigrams to 5-grams
        max_features=5000,
        sublinear_tf=True,       # log(tf) — reduces impact of very frequent terms
        strip_accents='unicode',
        lowercase=True,
    )

    if clf_type == 'knn':
        clf = KNeighborsClassifier(
            n_neighbors=5,
            metric='cosine',     # cosine distance on TF-IDF vectors
            algorithm='brute',   # required for cosine metric
        )
        return Pipeline([('tfidf', tfidf), ('clf', clf)])

    elif clf_type == 'svm':
        svm = LinearSVC(
            C=1.0,
            max_iter=2000,
            class_weight='balanced',  # handles class imbalance
        )
        # CalibratedClassifierCV wraps LinearSVC to give probability estimates
        clf = CalibratedClassifierCV(svm, cv=3)
        return Pipeline([('tfidf', tfidf), ('clf', clf)])

    elif clf_type == 'both':
        # Blend KNN + SVM via soft voting
        knn = KNeighborsClassifier(n_neighbors=5, metric='cosine', algorithm='brute')
        svm = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000, class_weight='balanced'), cv=3)
        # Note: VotingClassifier needs separate TF-IDF per sub-pipeline
        from sklearn.pipeline import make_pipeline
        knn_pipe = make_pipeline(
            TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=5000, sublinear_tf=True, lowercase=True),
            knn
        )
        svm_pipe = make_pipeline(
            TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=5000, sublinear_tf=True, lowercase=True),
            svm
        )
        voting = VotingClassifier(
            estimators=[('knn', knn_pipe), ('svm', svm_pipe)],
            voting='soft',
        )
        # VotingClassifier itself is the pipeline here (no separate TF-IDF needed)
        return voting

    else:
        raise ValueError(f"Unknown clf_type: {clf_type}. Use 'knn', 'svm', or 'both'.")


# ── Training ──────────────────────────────────────────────────────────────────

class FTIRMLScorer:
    """
    Train and use ML models for FTIR parameter scoring.

    Usage:
        ml = FTIRMLScorer()

        # Train (needs labeled data)
        ml.train_from_excel("ftir_labeled.xlsx")

        # Predict on new text
        score = ml.predict_score("engine making noise while driving", "subject")
    """

    def __init__(self, clf_type: str = 'both'):
        self.clf_type = clf_type
        self.models = {}          # param -> fitted Pipeline
        self.trained_params = []  # which params have trained models

    def prepare_training_data(self, df: pd.DataFrame, param: str) -> tuple:
        """
        From a labeled dataframe, extract text + labels for one parameter.
        Expects columns: 'text_{param}' and 'score_{param}' (manual scores).
        Returns (X_texts, y_labels).
        """
        text_col  = f"text_{param}"
        score_col = f"score_{param}"

        if text_col not in df.columns or score_col not in df.columns:
            raise ValueError(f"Missing columns '{text_col}' or '{score_col}' in dataframe")

        df_clean = df[[text_col, score_col]].dropna()
        df_clean = df_clean[df_clean[text_col].str.strip() != '']

        texts  = df_clean[text_col].tolist()
        labels = [score_to_label(int(s), param) for s in df_clean[score_col]]
        return texts, labels

    def train_from_excel(self, excel_path: str, min_samples_per_class: int = 5):
        """
        Train ML models from a manually-labeled Excel file.

        Excel must have columns:
          text_subject, score_subject,
          text_complaint, score_complaint,
          text_diagnosis, score_diagnosis,
          text_repair, score_repair
        """
        print(f"Loading training data from: {excel_path}")
        df = pd.read_excel(excel_path)
        df.columns = [c.lower().strip().replace(' ', '_') for c in df.columns]

        for param in PARAM_CONFIG:
            try:
                X, y = self.prepare_training_data(df, param)
            except ValueError as e:
                print(f"  [SKIP] {param}: {e}")
                continue

            # Check minimum class balance
            from collections import Counter
            counts = Counter(y)
            if min(counts.values()) < min_samples_per_class:
                print(f"  [SKIP] {param}: Insufficient samples per class {dict(counts)}")
                continue

            print(f"  Training {param} model — {len(X)} samples, classes: {dict(counts)}")
            pipe = build_pipeline(self.clf_type)

            # Cross-validation score
            try:
                cv_scores = cross_val_score(pipe, X, y, cv=min(3, min(counts.values())), scoring='accuracy')
                print(f"    CV accuracy: {cv_scores.mean():.2f} (+/- {cv_scores.std():.2f})")
            except Exception as e:
                print(f"    CV skipped: {e}")

            pipe.fit(X, y)
            self.models[param] = pipe
            self.trained_params.append(param)
            self._save_model(param, pipe)
            print(f"    Model saved: {param}")

        print(f"\nTrained parameters: {self.trained_params}")

    def _save_model(self, param: str, model):
        path = os.path.join(MODEL_DIR, f"{param}_model.pkl")
        with open(path, 'wb') as f:
            pickle.dump(model, f)

    def load_models(self):
        """Load all saved models from disk."""
        for param in PARAM_CONFIG:
            path = os.path.join(MODEL_DIR, f"{param}_model.pkl")
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    self.models[param] = pickle.load(f)
                self.trained_params.append(param)
                print(f"  Loaded model: {param}")

    def predict_label(self, text: str, param: str) -> str:
        """Predict quality label (good/partial/poor) for a text."""
        if param not in self.models:
            return None
        return self.models[param].predict([text])[0]

    def predict_score(self, text: str, param: str) -> int:
        """Predict score as integer using ML model."""
        label = self.predict_label(text, param)
        if label is None:
            return None
        return label_to_score(label, param)

    def predict_proba(self, text: str, param: str) -> dict:
        """Get probability distribution over labels."""
        if param not in self.models:
            return None
        pipe = self.models[param]
        try:
            probs = pipe.predict_proba([text])[0]
            classes = pipe.classes_
            return dict(zip(classes, probs))
        except AttributeError:
            return {"label": self.predict_label(text, param)}

    def is_trained(self, param: str) -> bool:
        return param in self.trained_params


# ── Blended Scorer (rules + ML) ───────────────────────────────────────────────

def blend_scores(rule_score: int, ml_score: int, ml_confidence: float,
                 ml_weight: float = 0.4) -> int:
    """
    Blend rule-based and ML scores.

    When ML confidence is high, trust ML more.
    When ML confidence is low, trust rules more.

    ml_weight: how much weight to give ML (0 = pure rules, 1 = pure ML)
    ml_confidence: probability of predicted class (0 to 1)
    """
    if ml_score is None:
        return rule_score
    effective_ml_weight = ml_weight * ml_confidence
    effective_rule_weight = 1 - effective_ml_weight
    blended = (rule_score * effective_rule_weight) + (ml_score * effective_ml_weight)
    return round(blended)


def evaluate_model(ml_scorer: FTIRMLScorer, test_excel: str):
    """
    Evaluate model accuracy on a test set.
    """
    df = pd.read_excel(test_excel)
    df.columns = [c.lower().strip().replace(' ', '_') for c in df.columns]

    for param in PARAM_CONFIG:
        if not ml_scorer.is_trained(param):
            continue
        try:
            X, y_true = ml_scorer.prepare_training_data(df, param)
            y_pred = [ml_scorer.predict_label(x, param) for x in X]
            print(f"\n=== {param.upper()} ===")
            print(classification_report(y_true, y_pred))
        except Exception as e:
            print(f"  Evaluation failed for {param}: {e}")
