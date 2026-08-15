"""
explainability.py — AI Explainability Engine
=============================================
Combines ML prediction output, feature importances, real-time simulation metrics,
and LLM decision intelligence to generate multi-tier explainability models.

Outputs:
  - Top contributing factors (Occupancy, Inflow Rate, Queue Length, Event Phase, etc.)
  - Machine explanation (technical feature weights & statistical bounds)
  - Operator explanation (human-readable operational reasoning for venue managers)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ContributingFactor:
    factor: str
    contribution: float          # 0.0 – 1.0 (normalised importance)
    raw_value: float             # raw metric value
    description: str = ""

    def to_dict(self) -> dict:
        return {
            "factor": self.factor,
            "contribution": round(self.contribution, 4),
            "raw_value": round(self.raw_value, 4),
            "description": self.description,
        }


@dataclass
class ExplanationPayload:
    node_id: str
    node_name: str
    top_factors: List[dict]
    machine_explanation: dict
    operator_explanation: str
    confidence: float
    risk_level: str

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "node_name": self.node_name,
            "top_factors": self.top_factors,
            "machine_explanation": self.machine_explanation,
            "operator_explanation": self.operator_explanation,
            "confidence": round(self.confidence, 4),
            "risk_level": self.risk_level,
        }


class ExplainabilityEngine:
    """
    Unified Explainability Layer combining ML + Physics Sim + LLM Reasoning.
    """

    FEATURE_MAPPING = {
        "crowd_pct": "Occupancy Rate",
        "inflow_rate": "Inflow Rate",
        "outflow_rate": "Outflow Rate",
        "queue_length": "Queue Length",
        "avg_neighbor_density": "Neighbor Pressure",
        "minutes_since_phase_start": "Event Phase Timing",
        "current_crowd": "Active Crowd Count",
    }

    def explain(
        self,
        node_id: str,
        node_name: str,
        fv: dict,
        ml_risk: float,
        feature_importances: Optional[dict],
        decision: dict,
    ) -> ExplanationPayload:
        """
        Generate complete dual explanation payload.
        """
        # 1. Compute contributing factors
        factors = self._compute_factors(fv, feature_importances)

        # 2. Build machine explanation
        machine_explanation = {
            "ml_risk_probability": round(ml_risk, 4),
            "feature_vector_snapshot": {
                k: round(v, 4) for k, v in fv.items() if isinstance(v, (int, float))
            },
            "feature_importances": feature_importances or {},
            "decision_confidence": decision.get("confidence", 85),
            "fallback_active": decision.get("fallback", False),
        }

        # 3. Build operator explanation
        top_factors_str = ", ".join([f"{f['factor']} ({f['contribution']*100:.0f}%)" for f in factors[:3]])
        reasoning = decision.get("reasoning", "")
        
        if reasoning:
            operator_explanation = reasoning
        else:
            operator_explanation = (
                f"Risk identified at {node_name} due to primary drivers: {top_factors_str}. "
                f"Action recommended: {decision.get('recommended_action', 'MONITOR')}."
            )

        return ExplanationPayload(
            node_id=node_id,
            node_name=node_name,
            top_factors=factors,
            machine_explanation=machine_explanation,
            operator_explanation=operator_explanation,
            confidence=float(decision.get("confidence", 85)) / 100.0 if decision.get("confidence", 85) > 1 else float(decision.get("confidence", 0.85)),
            risk_level=decision.get("risk_level", "LOW"),
        )

    def _compute_factors(
        self, fv: dict, feature_importances: Optional[dict]
    ) -> List[dict]:
        """Compute relative importance of top contributing features."""
        factors: List[ContributingFactor] = []

        if feature_importances:
            total_imp = sum(feature_importances.get(k, 0.01) for k in self.FEATURE_MAPPING) or 1.0
            for feat_key, display_name in self.FEATURE_MAPPING.items():
                imp = feature_importances.get(feat_key, 0.02)
                raw_val = fv.get(feat_key, 0.0)
                norm_contrib = imp / total_imp
                factors.append(ContributingFactor(
                    factor=display_name,
                    contribution=norm_contrib,
                    raw_value=raw_val,
                    description=f"{display_name}: {raw_val:.2f}",
                ))
        else:
            # Heuristic factor weights
            weights = {
                "Occupancy Rate": 0.35,
                "Inflow Rate": 0.25,
                "Queue Length": 0.20,
                "Neighbor Pressure": 0.10,
                "Outflow Rate": 0.05,
                "Event Phase Timing": 0.05,
            }
            for feat_key, display_name in self.FEATURE_MAPPING.items():
                if display_name not in weights:
                    continue
                raw_val = fv.get(feat_key, 0.0)
                w = weights[display_name]
                factors.append(ContributingFactor(
                    factor=display_name,
                    contribution=w,
                    raw_value=raw_val,
                    description=f"{display_name}: {raw_val:.2f}",
                ))

        # Normalise contributions
        total = sum(f.contribution for f in factors) or 1.0
        for f in factors:
            f.contribution /= total

        factors.sort(key=lambda x: x.contribution, reverse=True)
        return [f.to_dict() for f in factors[:5]]
