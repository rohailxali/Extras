"""
CineVault training pipeline.

Run: python -m src.models.train   (from project root)

Produces (in artifacts/):
  best_model.joblib        - full sklearn Pipeline (preprocessing + model)
  decision_tree.joblib     - tuned decision tree pipeline
  random_forest.joblib     - tuned random forest pipeline
  metrics.json             - real evaluation metrics for every candidate
  metadata.json            - dataset stats, feature list, class list
  label_mapping.json       - class index <-> rating label
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.clean import load_raw, clean
from src.features.engineer import (
    fit_vocab,
    transform,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    get_genre_columns,
    get_feature_columns,
)

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"
RANDOM_STATE = 42


def build_preprocessor(genre_cols: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    # genre_* columns are already 0/1 binary flags -> passthrough with
    # median imputation as a safety net only
    genre_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=0))])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
            ("genre", genre_pipe, genre_cols),
        ]
    )


def evaluate(model, X_test, y_test, label_encoder=None) -> dict:
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec_w = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec_w = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1_w = f1_score(y_test, preds, average="weighted", zero_division=0)
    f1_macro = f1_score(y_test, preds, average="macro", zero_division=0)
    prec_macro = precision_score(y_test, preds, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, preds, average="macro", zero_division=0)

    labels_sorted = sorted(y_test.unique().tolist())
    cm = confusion_matrix(y_test, preds, labels=labels_sorted)
    report = classification_report(
        y_test, preds, labels=labels_sorted, output_dict=True, zero_division=0
    )

    return {
        "accuracy": acc,
        "precision_weighted": prec_w,
        "recall_weighted": rec_w,
        "f1_weighted": f1_w,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": labels_sorted,
        "per_class_report": report,
    }


def main():
    t0 = time.time()
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    # ---------- Phase 1-2: load + clean (dataset forensics already run) ----
    raw = load_raw(str(Path(__file__).resolve().parents[2] / "data" / "netflix_titles.csv"))
    cleaned, clean_meta = clean(raw)
    print("Clean meta:", clean_meta)

    # ---------- split BEFORE any fitting of preprocessors/vocab (no leakage)
    X_full = cleaned.drop(columns=["rating"])
    y_full = cleaned["rating"]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_full, y_full, test_size=0.2, random_state=RANDOM_STATE, stratify=y_full
    )

    # ---------- Phase 3: feature engineering (vocab fit on TRAIN only) -----
    vocab = fit_vocab(X_train_raw)
    genre_cols = get_genre_columns(vocab)
    feature_cols = get_feature_columns(vocab)

    X_train = transform(X_train_raw, vocab)[feature_cols]
    X_test = transform(X_test_raw, vocab)[feature_cols]

    class_counts = y_train.value_counts()
    min_class_count = int(class_counts.min())
    n_splits = max(2, min(5, min_class_count))
    print(f"Using StratifiedKFold(n_splits={n_splits}); smallest train class = {min_class_count}")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    preprocessor = build_preprocessor(genre_cols)

    results = {}

    # ---------- Phase 4: Decision Tree baseline + tuning -------------------
    dt_pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")),
        ]
    )
    dt_baseline_params = {}
    dt_pipe.set_params(**dt_baseline_params)
    dt_pipe.fit(X_train, y_train)
    results["decision_tree_baseline"] = evaluate(dt_pipe, X_test, y_test)
    print("DT baseline acc:", results["decision_tree_baseline"]["accuracy"])

    dt_grid = {
        "clf__max_depth": [5, 8, 12, 16, None],
        "clf__min_samples_split": [2, 5, 10, 20],
        "clf__min_samples_leaf": [1, 2, 5, 10],
        "clf__criterion": ["gini", "entropy"],
    }
    dt_search = GridSearchCV(
        dt_pipe, dt_grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True
    )
    dt_search.fit(X_train, y_train)
    dt_tuned = dt_search.best_estimator_
    results["decision_tree_tuned"] = evaluate(dt_tuned, X_test, y_test)
    results["decision_tree_tuned"]["best_params"] = dt_search.best_params_
    results["decision_tree_tuned"]["cv_best_score_f1_macro"] = float(dt_search.best_score_)
    print("DT tuned acc:", results["decision_tree_tuned"]["accuracy"], dt_search.best_params_)

    # ---------- Phase 5-6: Random Forest + tuning (RandomizedSearchCV: ----
    # larger search space, dataset is medium-sized (~7000 train rows) so a
    # full grid over RF params would be needlessly expensive) -------------
    rf_pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1)),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    results["random_forest_baseline"] = evaluate(rf_pipe, X_test, y_test)
    print("RF baseline acc:", results["random_forest_baseline"]["accuracy"])

    rf_param_dist = {
        "clf__n_estimators": [100, 200, 300, 400],
        "clf__max_depth": [8, 12, 16, 20, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2"],
        "clf__criterion": ["gini", "entropy"],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe,
        rf_param_dist,
        n_iter=25,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    rf_tuned = rf_search.best_estimator_
    results["random_forest_tuned"] = evaluate(rf_tuned, X_test, y_test)
    results["random_forest_tuned"]["best_params"] = rf_search.best_params_
    results["random_forest_tuned"]["cv_best_score_f1_macro"] = float(rf_search.best_score_)
    print("RF tuned acc:", results["random_forest_tuned"]["accuracy"], rf_search.best_params_)

    # ---------- Phase 7: model selection ------------------------------------
    # Dataset is heavily imbalanced (largest class 36%, several classes <5%)
    # -> select on macro F1 (treats every class equally) rather than raw
    # accuracy, which a model could inflate by only ever predicting TV-MA.
    candidates = {
        "Decision Tree (baseline)": (dt_pipe, results["decision_tree_baseline"]),
        "Decision Tree (tuned)": (dt_tuned, results["decision_tree_tuned"]),
        "Random Forest (baseline)": (rf_pipe, results["random_forest_baseline"]),
        "Random Forest (tuned)": (rf_tuned, results["random_forest_tuned"]),
    }
    best_name = max(candidates, key=lambda k: candidates[k][1]["f1_macro"])
    best_model, best_metrics = candidates[best_name]
    print("SELECTED MODEL:", best_name, "macro-F1 =", best_metrics["f1_macro"])

    # ---------- Phase 8: persist artifacts ---------------------------------
    joblib.dump(best_model, ARTIFACTS_DIR / "best_model.joblib")
    joblib.dump(dt_tuned, ARTIFACTS_DIR / "decision_tree.joblib")
    joblib.dump(rf_tuned, ARTIFACTS_DIR / "random_forest.joblib")

    classes_sorted = sorted(y_full.unique().tolist())
    label_mapping = {str(i): c for i, c in enumerate(classes_sorted)}

    metrics_out = {
        k: {
            kk: vv
            for kk, vv in v.items()
            if kk not in ("per_class_report",)  # kept separately below, full precision
        }
        for k, v in results.items()
    }
    for k, v in results.items():
        metrics_out[k]["per_class_report"] = v["per_class_report"]
    metrics_out["selected_model"] = best_name
    metrics_out["selection_criterion"] = "f1_macro (dataset is imbalanced; macro F1 weighs every class equally)"
    metrics_out["train_rows"] = int(len(X_train))
    metrics_out["test_rows"] = int(len(X_test))
    metrics_out["cv_folds_used"] = n_splits

    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2, default=float)

    metadata = {
        "dataset_source": "Dataset.csv (uploaded)",
        "raw_rows": int(len(raw)),
        "rows_after_cleaning": int(len(cleaned)),
        "dropped_rating_classes": ["NC-17", "UR"],
        "merged_rating_classes": {"TV-Y7-FV": "TV-Y7"},
        "final_classes": classes_sorted,
        "n_classes": len(classes_sorted),
        "class_distribution": y_full.value_counts().to_dict(),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "genre_features": genre_cols,
        "top_genres_vocab": vocab["top_genres"],
        "top_countries_vocab": vocab["top_countries"],
        "best_model_name": best_name,
        "training_time_seconds": round(time.time() - t0, 1),
    }
    with open(ARTIFACTS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    with open(ARTIFACTS_DIR / "label_mapping.json", "w") as f:
        json.dump(label_mapping, f, indent=2)

    # also persist the fitted vocab (needed identically at inference time)
    with open(ARTIFACTS_DIR / "feature_vocab.json", "w") as f:
        json.dump(vocab, f, indent=2)

    print(f"\nDone in {time.time()-t0:.1f}s. Artifacts written to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
