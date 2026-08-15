"""
decision_intelligence.py — AI Decision Intelligence Layer
===========================================================
Sits between ML Prediction Engine / Simulation Engine and Optimizer / Routing Engine.

Architecture:
    Simulation State + ML Predictions
                 ↓
    Groq Decision Agent (LLM)  [Fallback: Intelligent Rules]
                 ↓
    Explainability Engine (ML + LLM Dual Explanation)
                 ↓
    Structured AI Decisions & Operational Alerts
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Deque, Dict, List, Optional, Tuple

from services.groq_service import GroqDecisionAgent
from explainability import ExplainabilityEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class AIDecision:
    """Structured AI operational decision for a node."""
    node_id: str
    node_name: str
    node_type: str
    risk_level: str                         # LOW | MEDIUM | HIGH | CRITICAL
    confidence: float                       # 0 - 100
    recommended_action: str                 # MONITOR | ALERT | REROUTE | EVACUATE
    crowd_diversion_percentage: float       # 0 – 50
    staffing_recommendation: str
    signage_recommendation: str
    estimated_impact: str
    reasoning: str                          # natural language LLM reasoning
    explanation: dict                       # ExplainabilityPayload dict
    current_crowd_pct: float
    predicted_risk: float
    lead_time_s: float
    fallback: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "node_name": self.node_name,
            "node_type": self.node_type,
            "risk_level": self.risk_level,
            "confidence": round(self.confidence, 1),
            "recommended_action": self.recommended_action,
            "crowd_diversion_percentage": round(self.crowd_diversion_percentage, 1),
            "staffing_recommendation": self.staffing_recommendation,
            "signage_recommendation": self.signage_recommendation,
            "estimated_impact": self.estimated_impact,
            "reasoning": self.reasoning,
            "explanation": self.explanation,
            "current_crowd_pct": round(self.current_crowd_pct, 4),
            "predicted_risk": round(self.predicted_risk, 4),
            "lead_time_s": round(self.lead_time_s, 1),
            "fallback": self.fallback,
            "timestamp": self.timestamp,
        }


@dataclass
class AlertMessage:
    """Human-in-the-Loop Operational Alert."""
    severity: str                # LOW | MEDIUM | HIGH | CRITICAL
    node_id: str
    node_name: str
    message: str
    actions: List[str]
    confidence: float
    estimated_impact: str
    fallback: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "node_id": self.node_id,
            "node_name": self.node_name,
            "message": self.message,
            "actions": self.actions,
            "confidence": round(self.confidence, 1),
            "estimated_impact": self.estimated_impact,
            "fallback": self.fallback,
            "timestamp": self.timestamp,
        }


# ---------------------------------------------------------------------------
# Decision Intelligence Engine
# ---------------------------------------------------------------------------

class DecisionIntelligence:
    """
    AI Decision Intelligence Orchestrator.
    Combines Groq LLM Decision Agent with Explainability Engine.
    """

    def __init__(self, groq_agent: Optional[GroqDecisionAgent] = None):
        self.groq_agent = groq_agent or GroqDecisionAgent()
        self.explainability = ExplainabilityEngine()

        self._risk_history: Dict[str, Deque[float]] = {}
        self._crowd_history: Dict[str, Deque[float]] = {}
        self._last_decision: Dict[str, AIDecision] = {}
        self._active_alerts: Dict[str, AlertMessage] = {}
        self._decision_count = 0

    def analyze(
        self,
        sim_engine,                     # SimulationEngine instance
        risks: Dict[str, float],        # node_id -> P(bottleneck)
        predictor=None,                 # PredictionEngine
    ) -> Tuple[List[AIDecision], List[AlertMessage], float]:
        """
        Analyze venue state and generate structured decisions + alerts + safety score.
        """
        decisions: List[AIDecision] = []
        alerts: List[AlertMessage] = []
        phase = sim_engine.current_phase.value
        venue_info = sim_engine.venue_data.get("venue", {})
        venue_name = venue_info.get("name", "Venue")
        venue_type = venue_info.get("type", "stadium")

        for nid, node in sim_engine.nodes.items():
            risk = risks.get(nid, 0.0)

            # Update rolling history
            if nid not in self._risk_history:
                self._risk_history[nid] = deque(maxlen=20)
                self._crowd_history[nid] = deque(maxlen=20)
            self._risk_history[nid].append(risk)
            self._crowd_history[nid].append(node.crowd_pct)

            # Feature vector
            fv = sim_engine.get_feature_vector(nid)

            # Skip low risk / low crowd nodes to conserve calls
            if risk < 0.30 and node.crowd_pct < 0.40:
                continue

            # Build context for LLM Decision Agent
            context = {
                "node_id": nid,
                "node_name": node.name,
                "node_type": node.type,
                "venue_name": venue_name,
                "venue_type": venue_type,
                "predicted_risk_pct": risk * 100,
                "crowd_pct": node.crowd_pct * 100,
                "queue_length": node.queue,
                "inflow_rate": node.inflow,
                "outflow_rate": node.outflow,
                "event_phase": phase,
                "neighbor_pressure": fv.get("avg_neighbor_density", 0) * 100,
                "active_reroutes_count": len(sim_engine._active_reroutes),
            }

            # 1. Generate LLM Decision (with rule fallback)
            llm_decision = self.groq_agent.generate_decision(context)

            # 2. Compute lead time
            lead_time = self._compute_lead_time(node, fv)

            # 3. Generate Explainability Payload
            feat_importances = predictor.feature_importances if predictor and predictor.is_ready else None
            explanation = self.explainability.explain(
                node_id=nid,
                node_name=node.name,
                fv=fv,
                ml_risk=risk,
                feature_importances=feat_importances,
                decision=llm_decision,
            )

            # 4. Build AIDecision object
            decision = AIDecision(
                node_id=nid,
                node_name=node.name,
                node_type=node.type,
                risk_level=llm_decision.get("risk_level", "LOW"),
                confidence=float(llm_decision.get("confidence", 85)),
                recommended_action=llm_decision.get("recommended_action", "MONITOR"),
                crowd_diversion_percentage=float(llm_decision.get("crowd_diversion_percentage", 0)),
                staffing_recommendation=llm_decision.get("staffing_recommendation", ""),
                signage_recommendation=llm_decision.get("signage_recommendation", ""),
                estimated_impact=llm_decision.get("estimated_impact", ""),
                reasoning=llm_decision.get("reasoning", ""),
                explanation=explanation.to_dict(),
                current_crowd_pct=node.crowd_pct,
                predicted_risk=risk,
                lead_time_s=lead_time,
                fallback=llm_decision.get("fallback", False),
            )

            decisions.append(decision)
            self._last_decision[nid] = decision
            self._decision_count += 1

            # 5. Generate Human-in-the-Loop Alert for HIGH/CRITICAL
            if decision.risk_level in ("HIGH", "CRITICAL"):
                alert_dict = self.groq_agent.generate_alert(context, llm_decision)
                alert = AlertMessage(
                    severity=alert_dict["severity"],
                    node_id=nid,
                    node_name=node.name,
                    message=alert_dict["message"],
                    actions=alert_dict["actions"],
                    confidence=alert_dict["confidence"],
                    estimated_impact=alert_dict["estimated_impact"],
                    fallback=alert_dict.get("fallback", False),
                )
                alerts.append(alert)
                self._active_alerts[nid] = alert

        # 6. Compute Venue Safety Score
        safety_score = self._compute_safety_score(sim_engine, risks)

        return decisions, alerts, safety_score

    def _compute_lead_time(self, node, fv: dict) -> float:
        crowd = node.crowd
        capacity = node.capacity
        net = fv.get("inflow_rate", 0) - fv.get("outflow_rate", 0)
        threshold = capacity * 0.90
        if crowd >= threshold:
            return 0.0
        if net <= 0:
            return 300.0
        return min(300.0, (threshold - crowd) / max(net, 0.01))

    def _compute_safety_score(self, sim_engine, risks: Dict[str, float]) -> float:
        if not risks:
            return 100.0
        crowd_pcts = [n.crowd_pct for n in sim_engine.nodes.values()]
        max_cong = max(crowd_pcts) if crowd_pcts else 0
        risk_vals = list(risks.values())
        avg_risk = sum(risk_vals) / len(risk_vals) if risk_vals else 0
        crit_count = sum(1 for r in risk_vals if r > 0.85)
        penalty = 35 * max_cong + 30 * avg_risk + 15 * crit_count
        return round(max(0.0, min(100.0, 100.0 - penalty)), 1)

    def get_stats(self) -> dict:
        return {
            "total_decisions": self._decision_count,
            "active_alerts": len(self._active_alerts),
            "groq_ready": self.groq_agent.is_ready,
            "groq_stats": self.groq_agent.get_stats(),
        }

    def reset(self):
        self._risk_history.clear()
        self._crowd_history.clear()
        self._last_decision.clear()
        self._active_alerts.clear()
        self._decision_count = 0
