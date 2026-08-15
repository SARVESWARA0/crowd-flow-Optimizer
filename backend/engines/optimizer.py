"""
optimizer.py — Rerouting Decision Orchestrator
===============================================
Bridges the prediction engine output → routing engine decision → simulation engine action.

Decision logic:
  1. For each node, get predicted risk P(bottleneck in 60s) from ML model
     (falls back to rule-based threshold if model not loaded)
  2. If risk > TRIGGER_THRESHOLD and node not already rerouted:
       → ask routing engine for best alternate
       → if cost saving > MIN_IMPROVEMENT: apply reroute
  3. Hysteresis: active reroutes cancelled only when risk drops below CANCEL_THRESHOLD
  4. Anti-flap: minimum N ticks between reroute toggles for same node
  5. Records full decision log for counterfactual + explainability panel

Key equation (from brief):
    Reroute trigger: PredictedRisk > threshold AND AlternateRouteCost < CurrentRouteCost - margin
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Deque, Dict, List, Optional, Tuple

from decision_intelligence import DecisionIntelligence, AIDecision, AlertMessage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRIGGER_THRESHOLD  = 0.72   # P(bottleneck) above which we consider rerouting
CANCEL_THRESHOLD   = 0.45   # P below which we cancel active reroute (hysteresis)
MIN_IMPROVEMENT    = 0.05   # minimum cost saving fraction to justify reroute
ANTI_FLAP_TICKS    = 15     # minimum ticks between reroute state changes per node


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class OptimizerDecision:
    tick: int
    sim_time_s: float
    node_id: str
    action: str                   # "reroute_applied" | "reroute_cancelled" | "hold"
    predicted_risk: float
    crowd_pct: float
    lead_time_s: float
    reroute_decision: Optional[dict]   # full RerouteDecision.to_dict()
    reasoning: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp
        return d


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

class Optimizer:
    """
    Orchestrates the predict → decide → reroute loop.

    Usage:
        optimizer = Optimizer(routing_engine)
        decisions = optimizer.step(simulation_engine, prediction_engine)
    """

    def __init__(
        self,
        routing_engine,
        trigger_threshold: float = TRIGGER_THRESHOLD,
        cancel_threshold:  float = CANCEL_THRESHOLD,
        min_improvement:   float = MIN_IMPROVEMENT,
        anti_flap_ticks:   int   = ANTI_FLAP_TICKS,
        reroute_intensity: float = 0.25,
        use_ml:            bool  = True,
        decision_intelligence: Optional[DecisionIntelligence] = None,
    ):
        self.router             = routing_engine
        self.trigger_threshold  = trigger_threshold
        self.cancel_threshold   = cancel_threshold
        self.min_improvement    = min_improvement
        self.anti_flap_ticks    = anti_flap_ticks
        self.reroute_intensity  = reroute_intensity
        self.use_ml             = use_ml

        # AI Decision Intelligence Layer
        self.di = decision_intelligence or DecisionIntelligence()

        # Per-node state
        self._last_action_tick: Dict[str, int] = {}   # anti-flap
        self._risk_history: Dict[str, Deque[float]] = {}  # rolling risk window

        # Decision log
        self.decision_log: List[OptimizerDecision] = []

        # AI decision outputs (refreshed each step)
        self._latest_ai_decisions: List[AIDecision] = []
        self._latest_alerts: List[AlertMessage] = []
        self._safety_score: float = 100.0
        self._total_crowd_redirected: float = 0.0

        # Metrics
        self.total_interventions = 0
        self.total_cancellations = 0

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def step(
        self,
        sim,           # SimulationEngine
        predictor,     # PredictionEngine (may be None → rule-based fallback)
        destination_node: str = "STAND_LOWER",
    ) -> List[OptimizerDecision]:
        """
        Run one optimizer cycle. Called each tick after the sim tick.
        Now powered by the AI Decision Intelligence Layer.
        Returns list of decisions made this cycle.
        """
        decisions: List[OptimizerDecision] = []

        # --- Get current node states ---
        node_states = {nid: n.to_dict() for nid, n in sim.nodes.items()}
        edge_states = self.router.get_edge_states_from_engine(sim._edge_map)

        # --- Get predicted risks ---
        risks: Dict[str, float] = {}

        if predictor and self.use_ml and predictor.is_ready:
            try:
                feature_vectors = [sim.get_feature_vector(nid) for nid in sim.nodes]
                risks = predictor.predict_batch(feature_vectors)
            except Exception as e:
                logger.warning(f"[Optimizer] ML predict failed, falling back: {e}")
                risks = self._rule_based_risks(sim)
        else:
            risks = self._rule_based_risks(sim)

        # --- Run AI Decision Intelligence Layer ---
        ai_decisions, alerts, safety_score = self.di.analyze(sim, risks, predictor)
        self._latest_ai_decisions = ai_decisions
        self._latest_alerts = alerts
        self._safety_score = safety_score

        # Build a lookup of AI decisions by node_id
        ai_decision_map: Dict[str, AIDecision] = {d.node_id: d for d in ai_decisions}

        # --- Update rolling risk histories ---
        for nid, risk in risks.items():
            if nid not in self._risk_history:
                self._risk_history[nid] = deque(maxlen=10)
            self._risk_history[nid].append(risk)

        # --- Evaluate each node ---
        for nid, risk in risks.items():
            node = sim.nodes.get(nid)
            if not node:
                continue

            crowd_pct = node.crowd_pct
            smoothed_risk = sum(self._risk_history[nid]) / len(self._risk_history[nid])

            # Get AI decision for this node (if any)
            ai_dec = ai_decision_map.get(nid)

            # Anti-flap guard
            last_action = self._last_action_tick.get(nid, -999)
            ticks_since = sim.tick_count - last_action

            # --- Check if we should CANCEL an active reroute ---
            if nid in sim._active_reroutes:
                # Use AI risk level for cancellation decision (if available)
                should_cancel = False
                if ai_dec and ai_dec.risk_level == "LOW":
                    should_cancel = True
                elif not ai_dec and smoothed_risk < self.cancel_threshold:
                    should_cancel = True

                if should_cancel and ticks_since >= self.anti_flap_ticks:
                    sim.cancel_reroute(nid)
                    self._last_action_tick[nid] = sim.tick_count
                    self.total_cancellations += 1
                    dec = OptimizerDecision(
                        tick=sim.tick_count,
                        sim_time_s=sim.sim_time_s,
                        node_id=nid,
                        action="reroute_cancelled",
                        predicted_risk=smoothed_risk,
                        crowd_pct=crowd_pct,
                        lead_time_s=0.0,
                        reroute_decision=None,
                        reasoning=f"AI risk level: {ai_dec.risk_level if ai_dec else 'LOW'} — risk dropped to {smoothed_risk:.2f}",
                    )
                    self.decision_log.append(dec)
                    decisions.append(dec)
                continue

            # --- Check if we should APPLY a new reroute ---
            # Use AI Decision Intelligence to determine trigger
            should_reroute = False
            reroute_intensity = self.reroute_intensity

            if ai_dec and ai_dec.recommended_action in ("REROUTE", "EVACUATE"):
                should_reroute = True
                # Use AI-computed diversion percentage
                reroute_intensity = ai_dec.crowd_diversion_percentage / 100.0
            elif not ai_dec and smoothed_risk >= self.trigger_threshold:
                should_reroute = True

            if not should_reroute:
                continue
            if ticks_since < self.anti_flap_ticks:
                continue
            # Skip non-bottleneck node types
            if node.type in ("stand", "vip", "exit"):
                continue

            # Lead-time from AI decision or computed
            if ai_dec:
                lead_time_s = ai_dec.lead_time_s
            else:
                net_flow_rate = node.inflow - node.outflow
                remaining_capacity = node.available_capacity
                if net_flow_rate > 0:
                    lead_time_s = remaining_capacity / net_flow_rate
                else:
                    lead_time_s = float(self.trigger_threshold) * 60

            # Ask router for a reroute decision
            try:
                reroute = self.router.compute_reroute_decision(
                    trigger_node_id=nid,
                    predicted_risk=smoothed_risk,
                    lead_time_s=lead_time_s,
                    destination=destination_node,
                    node_states=node_states,
                    edge_states=edge_states,
                    reroute_intensity=reroute_intensity,
                    min_cost_saving=self.min_improvement,
                )
            except Exception as e:
                logger.warning(f"[Optimizer] Routing failed for {nid}: {e}")
                continue

            if reroute is None:
                dec = OptimizerDecision(
                    tick=sim.tick_count, sim_time_s=sim.sim_time_s,
                    node_id=nid, action="hold",
                    predicted_risk=smoothed_risk, crowd_pct=crowd_pct,
                    lead_time_s=lead_time_s, reroute_decision=None,
                    reasoning=f"AI: {ai_dec.risk_level if ai_dec else 'N/A'} risk — No beneficial alternate route found",
                )
                self.decision_log.append(dec)
                continue

            # Apply the reroute
            sim.apply_reroute(
                node_id=nid,
                primary_edge_id=reroute.primary_edge_id,
                alt_edge_id=reroute.alt_edge_id,
                intensity=reroute.reroute_intensity,
                explanation=reroute.to_dict(),
            )
            self._last_action_tick[nid] = sim.tick_count
            self.total_interventions += 1
            # Track redirected crowd
            self._total_crowd_redirected += node.crowd * reroute_intensity

            # Build enhanced reasoning from AI decision
            reasoning = reroute.explanation
            if ai_dec:
                reasoning = f"[AI {ai_dec.risk_level}/{ai_dec.confidence:.0%}] {ai_dec.explanation}"

            dec = OptimizerDecision(
                tick=sim.tick_count, sim_time_s=sim.sim_time_s,
                node_id=nid, action="reroute_applied",
                predicted_risk=smoothed_risk, crowd_pct=crowd_pct,
                lead_time_s=lead_time_s,
                reroute_decision=reroute.to_dict(),
                reasoning=reasoning,
            )
            self.decision_log.append(dec)
            decisions.append(dec)
            logger.info(f"[Optimizer] AI Reroute at {nid}: risk_level={ai_dec.risk_level if ai_dec else 'rule-based'}, "
                        f"diversion={reroute_intensity:.0%}, lead={lead_time_s:.1f}s")

        return decisions

    # ------------------------------------------------------------------
    # Rule-based fallback (when ML not ready)
    # ------------------------------------------------------------------

    def _rule_based_risks(self, sim) -> Dict[str, float]:
        """
        Fallback risk estimate using linear projection.
        FutureCrowd = CurrentCrowd + (Inflow - Outflow) × T
        Risk = FutureCrowd / Capacity (clamped to 1.0)
        """
        risks = {}
        T = 60  # prediction horizon seconds
        for nid, node in sim.nodes.items():
            net = node.inflow - node.outflow
            future_crowd = node.crowd + net * T
            future_pct = min(future_crowd / node.capacity, 1.0) if node.capacity > 0 else 0.0
            # Map future_pct to risk: sigmoid-like transform so 90% → ~0.85 risk
            risk = 1.0 / (1.0 + pow(2.72, -8 * (future_pct - 0.75)))
            risks[nid] = round(risk, 4)
        return risks

    # ------------------------------------------------------------------
    # Snapshot / reporting
    # ------------------------------------------------------------------

    def get_latest_decisions(self, n: int = 5) -> List[dict]:
        return [d.to_dict() for d in self.decision_log[-n:]]

    def get_stats(self) -> dict:
        return {
            "total_interventions": self.total_interventions,
            "total_cancellations": self.total_cancellations,
            "active_nodes": len(self.decision_log),
            "safety_score": self._safety_score,
            "crowd_redirected": round(self._total_crowd_redirected, 0),
            "di_stats": self.di.get_stats(),
        }

    def get_ai_decisions(self) -> List[dict]:
        """Get latest AI Decision Intelligence outputs."""
        return [d.to_dict() for d in self._latest_ai_decisions]

    def get_alerts(self) -> List[dict]:
        """Get latest operator alerts."""
        return [a.to_dict() for a in self._latest_alerts]

    def get_safety_score(self) -> float:
        return self._safety_score

    def get_crowd_redirected(self) -> float:
        return round(self._total_crowd_redirected, 0)

    def reset(self):
        self._last_action_tick.clear()
        self._risk_history.clear()
        self.decision_log.clear()
        self.total_interventions = 0
        self.total_cancellations = 0
        self._latest_ai_decisions = []
        self._latest_alerts = []
        self._safety_score = 100.0
        self._total_crowd_redirected = 0.0
        self.di.reset()
