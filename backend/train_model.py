"""
train_model.py — Offline Training Pipeline for Congestion Risk & Decision Models
================================================================================
Generates synthetic training data by running the simulator across multiple venue presets
with randomised parameters, then trains:
  1. GradientBoostingClassifier (Congestion Risk Predictor)
  2. RandomForest / Regressor Models (Decision Intelligence Layer)

Run:
    python train_model.py [--runs 100] [--seed 42] [--all-venues] [--train-decision]

Output:
    data/model.pkl           — serialised sklearn predictor model
    data/model_meta.json     — accuracy, F1, feature importances, training config
    data/decision_model.pkl  — serialised decision intelligence models
    data/decision_meta.json  — decision intelligence metadata
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, mean_squared_error, r2_score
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

BASE_DIR = Path(__file__).parent
VENUE_DATA_PATH     = BASE_DIR / "data/venue_data.json"
VENUES_DIR          = BASE_DIR / "data/venues"
MODEL_PATH          = BASE_DIR / "data/model.pkl"
META_PATH           = BASE_DIR / "data/model_meta.json"
DECISION_MODEL_PATH = BASE_DIR / "data/decision_model.pkl"
DECISION_META_PATH  = BASE_DIR / "data/decision_meta.json"


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_run(
    venue_data: dict,
    seed: int,
    ticks: int = 900,
    enable_rerouting: bool = False,
) -> Tuple[List[Tuple[np.ndarray, int]], List[dict]]:
    """
    Run the simulator once with randomised parameters.
    Returns (prediction_samples, decision_samples).
    """
    rng = np.random.default_rng(seed)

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
    n_affected = int(rng.integers(1, 3))
    if gate_nodes:
        selected_gates = rng.choice(gate_nodes, size=min(n_affected, len(gate_nodes)), replace=False)
        for node in selected_gates:
            node["capacity"] = max(100, int(node["capacity"] * rng.uniform(0.15, 0.5)))

    # Boost arrival multipliers to force congestion samples
    for phase in vd["event_phases"]:
        vd["event_phases"][phase]["arrival_multiplier"] = float(
            rng.uniform(1.2, 3.5)
        )

    engine = SimulationEngine(
        venue_data=vd,
        rng_seed=seed,
        enable_rerouting=enable_rerouting,
    )

    pred_samples: List[Tuple[np.ndarray, int]] = []
    decision_samples: List[dict] = []
    history_buffer: List[dict] = []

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
            for nid, feat_arr in past_frame.items():
                current_pct = engine.nodes[nid].crowd_pct
                # Threshold for positive label in training set (0.75 for robust early warning training)
                label = 1 if current_pct > 0.75 else 0
                pred_samples.append((feat_arr, label))

                # Collect decision training sample
                node = engine.nodes[nid]
                fv = past_frame[nid]
                # Synthesise risk / optimal diversion label
                # Risk level: 0=LOW, 1=MEDIUM, 2=HIGH, 3=CRITICAL
                if current_pct >= 0.90:
                    risk_idx = 3
                    opt_diversion = 40.0
                    impact = 0.45
                elif current_pct >= 0.80:
                    risk_idx = 2
                    opt_diversion = 25.0
                    impact = 0.35
                elif current_pct >= 0.60:
                    risk_idx = 1
                    opt_diversion = 15.0
                    impact = 0.20
                else:
                    risk_idx = 0
                    opt_diversion = 0.0
                    impact = 0.05

                decision_samples.append({
                    "features": [
                        current_pct,                          # risk proxy
                        current_pct,                          # crowd_pct
                        fv[3] / 200.0,                        # inflow_rate (normalized)
                        fv[4] / 200.0,                        # outflow_rate (normalized)
                        fv[5] / 500.0,                        # queue_length (normalized)
                        fv[6],                                # avg_neighbor_density
                        fv[7] / 60.0,                         # minutes_since_phase_start
                        0.0,                                  # risk_trend (placeholder)
                        0.0,                                  # crowd_trend (placeholder)
                        fv[1] / 10000.0,                      # capacity (normalized)
                    ],
                    "risk_level": risk_idx,
                    "optimal_diversion": opt_diversion,
                    "impact": impact,
                })

    return pred_samples, decision_samples


def generate_dataset(
    venues: List[dict],
    n_runs: int = 100,
    ticks_per_run: int = 900,
    base_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """
    Run the simulator across provided venue presets and collect samples.
    """
    all_X: List[np.ndarray] = []
    all_y: List[int] = []
    all_decisions: List[dict] = []

    logger.info(f"Generating data: {len(venues)} venues × {n_runs} runs × {ticks_per_run} ticks ...")
    total_runs = len(venues) * n_runs
    completed = 0

    for v_idx, venue_data in enumerate(venues):
        v_name = venue_data.get("venue", {}).get("name", f"Venue #{v_idx}")
        logger.info(f"  Simulating venue '{v_name}' ...")
        for i in range(n_runs):
            seed = base_seed + v_idx * 1000 + i
            pred_samples, dec_samples = generate_run(venue_data, seed=seed, ticks=ticks_per_run)
            for feat, label in pred_samples:
                all_X.append(feat)
                all_y.append(label)
            all_decisions.extend(dec_samples)

            completed += 1
            if completed % 50 == 0 or completed == total_runs:
                logger.info(f"    {completed}/{total_runs} total runs completed — {len(all_X):,} samples so far")

    X = np.stack(all_X)
    y = np.array(all_y, dtype=np.int32)
    logger.info(f"Dataset ready: {X.shape[0]:,} samples, {X.shape[1]} features")
    logger.info(f"  Positive (bottleneck) rate: {y.mean():.2%}")
    return X, y, all_decisions


# ---------------------------------------------------------------------------
# Prediction Model Training
# ---------------------------------------------------------------------------

def train_predictor(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Tuple[Pipeline, dict]:
    """Train GradientBoostingClassifier for congestion risk prediction."""
    unique_classes = np.unique(y)
    stratify_arg = y if len(unique_classes) > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=stratify_arg
    )

    logger.info(f"Prediction Model Train: {len(X_train):,} | Test: {len(X_test):,}")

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

    pipeline = Pipeline([("clf", clf)])

    logger.info("Training GradientBoostingClassifier ...")
    pipeline.fit(X_train, y_train)

    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    accuracy  = accuracy_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred, average="binary")
    roc_auc   = roc_auc_score(y_test, y_proba)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc")

    logger.info(f"\n{'='*60}")
    logger.info(f"Prediction Model Test Accuracy : {accuracy:.4f}")
    logger.info(f"F1 Score                       : {f1:.4f}")
    logger.info(f"ROC-AUC                        : {roc_auc:.4f}")
    logger.info(f"CV ROC-AUC                     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    logger.info(f"{'='*60}")

    fi = dict(zip(FEATURE_COLUMNS, clf.feature_importances_.tolist()))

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
        "feature_columns": FEATURE_COLUMNS,
    }

    return pipeline, meta


# ---------------------------------------------------------------------------
# Decision Intelligence Model Training
# ---------------------------------------------------------------------------

def train_decision_models(decision_samples: List[dict], seed: int = 42) -> Tuple[dict, dict]:
    """
    Train Decision Intelligence models:
      - Risk Classifier (RandomForest)
      - Diversion Regressor (GradientBoostingRegressor)
      - Impact Estimator (Ridge)
    """
    logger.info("Training AI Decision Intelligence Models ...")

    X_dec = np.array([d["features"] for d in decision_samples], dtype=np.float32)
    y_risk = np.array([d["risk_level"] for d in decision_samples], dtype=np.int32)
    y_div = np.array([d["optimal_diversion"] for d in decision_samples], dtype=np.float32)
    y_imp = np.array([d["impact"] for d in decision_samples], dtype=np.float32)

    # 1. Risk Classifier
    risk_clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed)
    risk_clf.fit(X_dec, y_risk)
    risk_acc = accuracy_score(y_risk, risk_clf.predict(X_dec))
    logger.info(f"  Decision Risk Classifier Accuracy: {risk_acc:.4f}")

    # 2. Diversion Regressor
    div_reg = GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=seed)
    div_reg.fit(X_dec, y_div)
    div_r2 = r2_score(y_div, div_reg.predict(X_dec))
    logger.info(f"  Decision Diversion Regressor R²: {div_r2:.4f}")

    # 3. Impact Estimator
    # Append diversion % to features for impact estimation
    X_imp = np.hstack([X_dec, (y_div / 100.0).reshape(-1, 1)])
    imp_reg = Ridge(alpha=1.0)
    imp_reg.fit(X_imp, y_imp)
    imp_r2 = r2_score(y_imp, imp_reg.predict(X_imp))
    logger.info(f"  Decision Impact Estimator R²: {imp_r2:.4f}")

    models = {
        "risk_classifier": risk_clf,
        "diversion_regressor": div_reg,
        "impact_estimator": imp_reg,
    }

    meta = {
        "risk_classifier_accuracy": float(risk_acc),
        "diversion_regressor_r2": float(div_r2),
        "impact_estimator_r2": float(imp_r2),
        "total_samples": len(decision_samples),
    }

    return models, meta


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train crowd congestion predictor & decision intelligence models")
    parser.add_argument("--runs",         type=int, default=100, help="Number of simulation runs per venue")
    parser.add_argument("--ticks",        type=int, default=900, help="Ticks per simulation run")
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--all-venues",   action="store_true", help="Train on all venue presets in data/venues/")
    parser.add_argument("--output",       type=str, default=str(MODEL_PATH))
    args = parser.parse_args()

    # Discover venues
    venues = []
    if args.all_venues and VENUES_DIR.exists():
        for f in sorted(VENUES_DIR.glob("*.json")):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    venues.append(json.load(fh))
            except Exception as e:
                logger.warning(f"Could not load venue {f}: {e}")
    if not venues:
        with open(VENUE_DATA_PATH, "r", encoding="utf-8") as f:
            venues.append(json.load(f))

    logger.info(f"Training using {len(venues)} venue preset(s).")

    # Generate data
    X, y, decision_samples = generate_dataset(venues, n_runs=args.runs, ticks_per_run=args.ticks, base_seed=args.seed)

    # Train predictor model
    pipeline, meta = train_predictor(X, y, seed=args.seed)

    # Train decision intelligence models
    dec_models, dec_meta = train_decision_models(decision_samples, seed=args.seed)

    # Save predictor
    out_path  = Path(args.output)
    meta_path = out_path.parent / "model_meta.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "wb") as f:
        pickle.dump(pipeline, f)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Save decision models
    with open(DECISION_MODEL_PATH, "wb") as f:
        pickle.dump(dec_models, f)
    with open(DECISION_META_PATH, "w") as f:
        json.dump(dec_meta, f, indent=2)

    logger.info(f"\n✓ Predictor Model saved           → {out_path}")
    logger.info(f"✓ Predictor Meta saved            → {meta_path}")
    logger.info(f"✓ Decision Intelligence saved     → {DECISION_MODEL_PATH}")
    logger.info(f"✓ Decision Intelligence Meta saved → {DECISION_META_PATH}")


if __name__ == "__main__":
    main()
