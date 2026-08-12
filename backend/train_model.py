"""
train_model.py — Offline Training Pipeline for Congestion Risk Model
=====================================================================
Generates synthetic training data by running the simulator thousands of times
with randomised parameters, then trains a GradientBoostingClassifier.

Run:
    python train_model.py [--runs 500] [--seed 42] [--output data/model.pkl]

Output:
    data/model.pkl       — serialised sklearn model
    data/model_meta.json — accuracy, F1, feature importances, training config
    data/training_data.csv (optional) — raw feature table for inspection

Training data format (see ML_DATASET_SPEC.md for full spec):
    Features: current_crowd, capacity, crowd_pct, inflow_rate, outflow_rate,
              queue_length, avg_neighbor_density, minutes_since_phase_start,
              + 6 phase one-hot columns
    Label: did_exceed_threshold (bool) — exceeded 90% capacity within next 60 ticks
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

# ── local imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from simulation_engine import SimulationEngine
from prediction_engine import FEATURE_COLUMNS, BOTTLENECK_THRESHOLD, PREDICTION_HORIZON

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

VENUE_DATA_PATH = Path("data/venue_data.json")
MODEL_PATH      = Path("data/model.pkl")
META_PATH       = Path("data/model_meta.json")
TRAIN_DATA_PATH = Path("data/training_data.npy")


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_run(
    venue_data: dict,
    seed: int,
    ticks: int = 900,
    enable_rerouting: bool = False,
) -> List[Tuple[np.ndarray, int]]:
    """
    Run the simulator once with randomised parameters.
    Returns list of (feature_vector, label) pairs.

    Randomised parameters:
        - arrival rate multiplier: uniform [0.5, 1.5]
        - phase durations: ±30% jitter
        - random gate closures (0–2 gates at reduced capacity)
        - rng seed for stochastic arrivals
    """
    rng = np.random.default_rng(seed)

    # Randomise venue config
    import copy
    vd = copy.deepcopy(venue_data)

    # Jitter phase durations ±30%
    for phase in vd["event_phases"]:
        jitter = rng.uniform(0.7, 1.3)
        vd["event_phases"][phase]["duration_s"] = int(
            vd["event_phases"][phase]["duration_s"] * jitter
        )
    # Jitter arrival multipliers
    for phase in vd["event_phases"]:
        base = vd["event_phases"][phase]["arrival_multiplier"]
        if base > 0:
            vd["event_phases"][phase]["arrival_multiplier"] = float(
                rng.uniform(base * 0.6, base * 1.5)
            )

    # Random gate capacity reduction (simulate closure/bottleneck)
    gate_nodes = [n for n in vd["nodes"] if n["type"] == "gate"]
    n_affected = int(rng.integers(0, 3))
    for node in rng.choice(gate_nodes, size=min(n_affected, len(gate_nodes)), replace=False):
        node["capacity"] = int(node["capacity"] * rng.uniform(0.3, 0.9))

    engine = SimulationEngine(
        venue_data=vd,
        rng_seed=seed,
        enable_rerouting=enable_rerouting,
    )

    samples: List[Tuple[np.ndarray, int]] = []
    history_buffer: List[dict] = []   # circular window for labelling

    for tick_i in range(ticks):
        snapshot = engine.tick()

        # Store current features for each node
        frame = {}
        for nid in engine.nodes:
            fv = engine.get_feature_vector(nid)
            arr = np.array([fv.get(col, 0.0) for col in FEATURE_COLUMNS], dtype=np.float32)
            frame[nid] = arr
        history_buffer.append(frame)

        # Label frames that are PREDICTION_HORIZON ticks old
        label_idx = tick_i - PREDICTION_HORIZON
        if label_idx >= 0:
            past_frame = history_buffer[label_idx]
            current_snap = snapshot
            for nid, feat_arr in past_frame.items():
                current_pct = engine.nodes[nid].crowd_pct
                label = 1 if current_pct > BOTTLENECK_THRESHOLD else 0
                samples.append((feat_arr, label))

    return samples


def generate_dataset(
    venue_data: dict,
    n_runs: int = 500,
    ticks_per_run: int = 900,
    base_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run the simulator n_runs times and collect labelled samples.
    Returns X (features) and y (labels).
    """
    all_X: List[np.ndarray] = []
    all_y: List[int] = []

    logger.info(f"Generating training data: {n_runs} runs × {ticks_per_run} ticks/run ...")
    for i in range(n_runs):
        seed = base_seed + i
        samples = generate_run(venue_data, seed=seed, ticks=ticks_per_run)
        for feat, label in samples:
            all_X.append(feat)
            all_y.append(label)

        if (i + 1) % 50 == 0:
            logger.info(f"  {i+1}/{n_runs} runs done — {len(all_X):,} samples so far")

    X = np.stack(all_X)
    y = np.array(all_y, dtype=np.int32)
    logger.info(f"Dataset ready: {X.shape[0]:,} samples, {X.shape[1]} features")
    logger.info(f"  Positive (bottleneck) rate: {y.mean():.2%}")
    return X, y


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Tuple[Pipeline, dict]:
    """
    Train a GradientBoostingClassifier with class-weight balancing.
    Returns (fitted_pipeline, metrics_dict).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )

    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Class weights to handle imbalanced bottleneck labels
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    cw = dict(zip(classes, weights))

    clf = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        max_features="sqrt",
        min_samples_leaf=20,
        random_state=seed,
        validation_fraction=0.1,
        n_iter_no_change=15,
        tol=1e-4,
    )

    # We don't use StandardScaler for GBM (not needed), but wrapping
    # in a Pipeline makes serialisation + serving cleaner.
    pipeline = Pipeline([("clf", clf)])

    logger.info("Training GradientBoostingClassifier ...")
    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    accuracy  = accuracy_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred, average="binary")
    roc_auc   = roc_auc_score(y_test, y_proba)

    # Cross-validation for robustness check
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc")

    logger.info(f"\n{'='*60}")
    logger.info(f"Test Accuracy : {accuracy:.4f}")
    logger.info(f"F1 Score      : {f1:.4f}")
    logger.info(f"ROC-AUC       : {roc_auc:.4f}")
    logger.info(f"CV ROC-AUC    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    logger.info(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    # Feature importances
    fi = dict(zip(FEATURE_COLUMNS, clf.feature_importances_.tolist()))
    top_features = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
    logger.info(f"\nTop 5 features: {top_features}")
    logger.info(f"{'='*60}")

    meta = {
        "train_samples": int(len(X_train)),
        "test_samples":  int(len(X_test)),
        "positive_rate": float(y.mean()),
        "test_accuracy": float(accuracy),
        "test_f1":       float(f1),
        "test_roc_auc":  float(roc_auc),
        "cv_roc_auc_mean": float(cv_scores.mean()),
        "cv_roc_auc_std":  float(cv_scores.std()),
        "feature_importances": {k: round(float(v), 6) for k, v in fi.items()},
        "model_params": clf.get_params(),
        "feature_columns": FEATURE_COLUMNS,
        "bottleneck_threshold": BOTTLENECK_THRESHOLD,
        "prediction_horizon_ticks": PREDICTION_HORIZON,
    }

    return pipeline, meta


# ---------------------------------------------------------------------------
# Linear baseline comparison
# ---------------------------------------------------------------------------

def evaluate_linear_baseline(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Evaluate the rule-based linear predictor as a comparison baseline.
    Linear prediction uses crowd_pct + (inflow-outflow)*T / capacity
    """
    crowd_pct_col    = FEATURE_COLUMNS.index("crowd_pct")
    inflow_col       = FEATURE_COLUMNS.index("inflow_rate")
    outflow_col      = FEATURE_COLUMNS.index("outflow_rate")
    capacity_col     = FEATURE_COLUMNS.index("capacity")

    T = PREDICTION_HORIZON
    future_pct = X[:, crowd_pct_col] + (X[:, inflow_col] - X[:, outflow_col]) * T / np.maximum(X[:, capacity_col], 1)
    y_pred_linear = (future_pct > BOTTLENECK_THRESHOLD).astype(int)

    acc = accuracy_score(y, y_pred_linear)
    f1  = f1_score(y, y_pred_linear, average="binary", zero_division=0)
    logger.info(f"\nLinear baseline → Accuracy: {acc:.4f}, F1: {f1:.4f}")
    return {"accuracy": float(acc), "f1": float(f1)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train crowd congestion predictor")
    parser.add_argument("--runs",   type=int, default=500, help="Number of simulation runs for data gen")
    parser.add_argument("--ticks",  type=int, default=900, help="Ticks per simulation run")
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--venue",  type=str, default=str(VENUE_DATA_PATH))
    parser.add_argument("--output", type=str, default=str(MODEL_PATH))
    parser.add_argument("--save-data", action="store_true", help="Save training data to .npy")
    args = parser.parse_args()

    # Load venue
    with open(args.venue, "r") as f:
        venue_data = json.load(f)

    # Generate data
    X, y = generate_dataset(venue_data, n_runs=args.runs, ticks_per_run=args.ticks, base_seed=args.seed)

    if args.save_data:
        np.save(str(TRAIN_DATA_PATH).replace(".npy", "_X.npy"), X)
        np.save(str(TRAIN_DATA_PATH).replace(".npy", "_y.npy"), y)
        logger.info(f"Training data saved to {TRAIN_DATA_PATH}")

    # Evaluate linear baseline
    baseline_meta = evaluate_linear_baseline(X, y)

    # Train model
    pipeline, meta = train(X, y, seed=args.seed)
    meta["linear_baseline"] = baseline_meta

    # Save
    out_path  = Path(args.output)
    meta_path = out_path.parent / "model_meta.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "wb") as f:
        pickle.dump(pipeline, f)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"\n✓ Model saved → {out_path}")
    logger.info(f"✓ Metadata   → {meta_path}")
    logger.info(f"\nML vs Baseline:")
    logger.info(f"  ML Accuracy:       {meta['test_accuracy']:.4f}")
    logger.info(f"  Baseline Accuracy: {baseline_meta['accuracy']:.4f}")
    logger.info(f"  ML F1:             {meta['test_f1']:.4f}")
    logger.info(f"  Baseline F1:       {baseline_meta['f1']:.4f}")


if __name__ == "__main__":
    main()
