
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def calculate_metrics(y_true, y_pred, y_score=None):
    """
    Calculate binary classification metrics.
    The positive class is churn (1).
    """

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "roc_auc": np.nan
    }

    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(
            y_true, y_score
        )

    return metrics


def get_prediction_scores(model, X):
    """
    Return scores for the positive class (churn = 1).
    """

    if hasattr(model, "predict_proba"):

        positive_index = np.where(
            model.classes_ == 1
        )[0][0]

        return model.predict_proba(X)[:, positive_index]

    elif hasattr(model, "decision_function"):

        scores = model.decision_function(X)

        return scores if model.classes_[1] == 1 else -scores

    return None


def plot_confusion_matrix(
    y_true,
    y_pred,
    model_name="Model"
):
    """
    Display the confusion matrix for churn prediction.
    """

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(5, 4))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(f"{model_name} - Confusion Matrix")

    plt.tight_layout()
    plt.show()

    return cm


def evaluate_model_cv(
    model,
    X,
    y,
    cv_splits,
    preprocessor,
    model_name="Model"
):
    """
    Evaluate a classifier using shared CV folds.
    Record training and validation metrics.
    """

    fold_results = []

    oof_predictions = np.full(len(y), -1, dtype=int)
    oof_scores = np.full(len(y), np.nan)

    for fold, (tr_idx, val_idx) in enumerate(
        cv_splits, start=1
    ):

        # Get training and validation data
        X_tr = X.iloc[tr_idx]
        y_tr = y.iloc[tr_idx]

        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        # Create a fresh pipeline for each fold
        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", clone(model))
        ])

        # Fit using training fold only
        pipeline.fit(X_tr, y_tr)

        # Training predictions
        train_pred = pipeline.predict(X_tr)
        train_scores = get_prediction_scores(
            pipeline, X_tr
        )

        # Validation predictions
        val_pred = pipeline.predict(X_val)
        val_scores = get_prediction_scores(
            pipeline, X_val
        )

        # Calculate metrics
        train_metrics = calculate_metrics(
            y_tr, train_pred, train_scores
        )

        val_metrics = calculate_metrics(
            y_val, val_pred, val_scores
        )

        # Store out-of-fold predictions
        oof_predictions[val_idx] = val_pred

        if val_scores is not None:
            oof_scores[val_idx] = val_scores

        # Record fold results
        row = {
            "model": model_name,
            "fold": fold
        }

        for metric, value in train_metrics.items():
            row[f"train_{metric}"] = value

        for metric, value in val_metrics.items():
            row[f"val_{metric}"] = value

        fold_results.append(row)

    assert np.all(oof_predictions != -1)

    results_df = pd.DataFrame(fold_results)

    return results_df, oof_predictions, oof_scores


def summarize_cv_results(
    fold_results,
    model_name,
    preprocessing_name
):
    """
    Summarize training and validation CV performance.
    """

    summary = {
        "model": model_name,
        "preprocessing": preprocessing_name
    }

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]

    for split in ["train", "val"]:

        for metric in metrics:

            column = f"{split}_{metric}"

            summary[f"{column}_mean"] = (
                fold_results[column].mean()
            )

            summary[f"{column}_std"] = (
                fold_results[column].std(ddof=0)
            )

    summary["f1_gap"] = (
        summary["train_f1_mean"]
        - summary["val_f1_mean"]
    )

    return summary


def create_comparison_table(log_df):
    """
    Compare completed experiments ranked by validation F1.
    """

    successful = log_df[
        log_df["status"] == "success"
    ].copy()

    columns = [
        "experiment_id",
        "model",
        "parameters",
        "preprocessing",
        "train_accuracy_mean",
        "val_accuracy_mean",
        "val_precision_mean",
        "val_recall_mean",
        "train_f1_mean",
        "val_f1_mean",
        "val_f1_std",
        "val_roc_auc_mean",
        "f1_gap"
    ]

    comparison = successful.reindex(columns=columns)

    comparison = comparison.sort_values(
        by=["val_f1_mean", "val_roc_auc_mean"],
        ascending=False
    ).reset_index(drop=True)

    return comparison



import json
import uuid
import time
import sklearn

from datetime import datetime, timezone
from pathlib import Path


def run_experiment(
    model,
    model_name,
    X,
    y,
    config,
    preprocessing_name="Scaled",
    results_dir="results",
    notes=""
):
    """Evaluate a model and persist successful or failed trials."""

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = results_dir / "experiment_log.csv"

    experiment_id = uuid.uuid4().hex
    start_time = time.perf_counter()

    record = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "parameters": "{}",
        "preprocessing": preprocessing_name,
        "random_state": config["random_state"],
        "cv_folds": len(config["cv_splits"]),
        "sklearn_version": sklearn.__version__,
        "notes": notes,
        "error": ""
    }

    result = None

    try:
        record["parameters"] = json.dumps(
            model.get_params(),
            default=str,
            sort_keys=True
        )

        preprocessors = {
            "Scaled": config["preprocessor_scaled"],
            "Unscaled": config["preprocessor_unscaled"]
        }

        folds, predictions, scores = evaluate_model_cv(
            model=model,
            X=X,
            y=y,
            cv_splits=config["cv_splits"],
            preprocessor=preprocessors[preprocessing_name],
            model_name=model_name
        )

        summary = summarize_cv_results(
            folds,
            model_name,
            preprocessing_name
        )

        folds.to_csv(
            results_dir / f"{experiment_id}_folds.csv",
            index=False
        )

        np.savez_compressed(
            results_dir / f"{experiment_id}_oof.npz",
            predictions=predictions,
            scores=scores,
            indices=X.index.to_numpy()
        )

        record.update(summary)
        record["status"] = "success"

        result = folds, summary, predictions, scores

    except Exception as e:
        record["status"] = "failed"
        record["error"] = f"{type(e).__name__}: {e}"

    record["runtime_seconds"] = (
        time.perf_counter() - start_time
    )

    if log_path.exists():
        log = pd.read_csv(log_path)
    else:
        log = pd.DataFrame()

    log = pd.concat(
        [log, pd.DataFrame([record])],
        ignore_index=True
    )

    log.to_csv(log_path, index=False)

    print(f"{model_name}: {record['status']}")

    if record["error"]:
        print(record["error"])

    return result
