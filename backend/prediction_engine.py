"""
prediction_engine.py — ML Congestion Risk Predictor
=====================================================
Gradient-boosted binary classifier predicting P(bottleneck within 60s) per node.

Feature vector (9 continuous + 6 phase one-hot = 15 features):
    current_crowd, capacity, crowd_pct, inflow_rate, outflow_rate,
    queue_length, avg_neighbor_density, minutes_since_phase_start,
    + phase one-hot (pre, entry_surge, event, interval, exit_surge, post)

Label: did this node exceed 90% capacity within 60 ticks?

Also implements linear baseline for comparison:
    FutureCrowd_linear = CurrentCrowd + (Inflow - Outflow) × T

Model is persisted to/from data/model.pkl and data/model_meta.json.
"""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Feature column order — must match training data
FEATURE_COLUMNS = [
    "current_crowd",
    "capacity",
    "crowd_pct",
    "inflow_rate",
    "outflow_rate",
    "queue_length",
    "avg_neighbor_density",
    "minutes_since_phase_start",
    "phase_pre",
    "phase_entry_surge",
    "phase_event",
    "phase_interval",
    "phase_exit_surge",
    "phase_post",
]

BOTTLENECK_THRESHOLD = 0.90   # crowd_pct level that counts as "bottleneck"
PREDICTION_HORIZON   = 60     # ticks/seconds ahead to predict


class PredictionEngine:
    """
    Online inference engine for the trained congestion risk model.
    Falls back to linear baseline if model not loaded.
    """

    def __init__(self, model_path: str = "data/model.pkl", meta_path: str = "data/model_meta.json"):
        self.model_path = Path(model_path)
        self.meta_path  = Path(meta_path)
        self.model      = None
        self.meta: dict = {}
        self.is_ready   = False
        self._load_model()

    def _load_model(self):
        if self.model_path.exists():
            try:
                with open(self.model_path, "rb") as f:
                    self.model = pickle.load(f)
                if self.meta_path.exists():
                    with open(self.meta_path, "r") as f:
                        self.meta = json.load(f)
                self.is_ready = True
                logger.info(f"[Predictor] Model loaded from {self.model_path} "
                            f"(trained {self.meta.get('train_samples', '?')} samples, "
                            f"accuracy={self.meta.get('test_accuracy', '?'):.3f})")
            except Exception as e:
                logger.warning(f"[Predictor] Failed to load model: {e}. Using linear baseline.")
        else:
            logger.info("[Predictor] No trained model found. Using rule-based linear baseline.")

    def _feature_vector_to_array(self, fv: dict) -> np.ndarray:
        """Convert a feature dict (from SimulationEngine.get_feature_vector) to ndarray."""
        return np.array([fv.get(col, 0.0) for col in FEATURE_COLUMNS], dtype=np.float32)

    def predict_single(self, feature_vector: dict) -> Tuple[float, float]:
        """
        Predict P(bottleneck) for a single node.
        Returns: (ml_risk, linear_baseline_risk)
        """
        linear_risk = self._linear_baseline(feature_vector)

        if not self.is_ready:
            return linear_risk, linear_risk

        X = self._feature_vector_to_array(feature_vector).reshape(1, -1)
        try:
            proba = self.model.predict_proba(X)[0]
            ml_risk = float(proba[1]) if len(proba) > 1 else float(proba[0])
        except Exception as e:
            logger.debug(f"[Predictor] Inference error: {e}")
            ml_risk = linear_risk

        return ml_risk, linear_risk

    def predict_batch(self, feature_vectors: List[dict]) -> Dict[str, float]:
        """
        Batch predict for all nodes. Returns {node_id: P(bottleneck)}.
        """
        if not feature_vectors:
            return {}

        results: Dict[str, float] = {}

        if self.is_ready:
            node_ids = [fv["node_id"] for fv in feature_vectors]
            X = np.array([self._feature_vector_to_array(fv) for fv in feature_vectors])
            try:
                probas = self.model.predict_proba(X)
                for nid, proba in zip(node_ids, probas):
                    results[nid] = float(proba[1]) if len(proba) > 1 else float(proba[0])
                return results
            except Exception as e:
                logger.debug(f"[Predictor] Batch inference error: {e}")

        # Fallback
        for fv in feature_vectors:
            nid = fv["node_id"]
            results[nid] = self._linear_baseline(fv)
        return results

    def _linear_baseline(self, fv: dict) -> float:
        """
        Linear projection baseline:
        FutureCrowd = CurrentCrowd + (Inflow - Outflow) × T
        Returns P(future_pct > 0.90) as a deterministic 0/1 mapped to float.
        """
        crowd    = fv.get("current_crowd", 0.0)
        capacity = fv.get("capacity", 1.0)
        inflow   = fv.get("inflow_rate", 0.0)
        outflow  = fv.get("outflow_rate", 0.0)
        T = PREDICTION_HORIZON

        future_crowd = crowd + (inflow - outflow) * T
        future_pct   = future_crowd / capacity if capacity > 0 else 0.0

        # Sigmoid-style soft probability
        x = future_pct - BOTTLENECK_THRESHOLD
        risk = 1.0 / (1.0 + pow(2.72, -10 * x))
        return round(float(risk), 4)

    def get_risk_summary(self, feature_vectors: List[dict]) -> dict:
        """
        Returns per-node risks plus summary stats.
        Used in the metrics panel.
        """
        risks = self.predict_batch(feature_vectors)
        if not risks:
            return {"per_node": {}, "max_risk": 0.0, "avg_risk": 0.0, "high_risk_nodes": []}

        vals = list(risks.values())
        high_risk = [nid for nid, r in risks.items() if r > TRIGGER_THRESHOLD_REPORT]

        return {
            "per_node": {k: round(v, 4) for k, v in risks.items()},
            "max_risk": round(max(vals), 4),
            "avg_risk": round(sum(vals) / len(vals), 4),
            "high_risk_nodes": high_risk,
            "model_active": self.is_ready,
            "model_meta": self.meta,
        }

    @property
    def feature_importances(self) -> Optional[dict]:
        if not self.is_ready:
            return None
        try:
            fi = self.model.feature_importances_
            return dict(zip(FEATURE_COLUMNS, [round(float(v), 4) for v in fi]))
        except AttributeError:
            return None


TRIGGER_THRESHOLD_REPORT = 0.65  # for high_risk_nodes list in summary
