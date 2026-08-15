"""
groq_service.py — Groq LLM Decision Intelligence Service
===========================================================
Groq API integration providing real-time AI Decision Intelligence
for the CrowdFlow AI Command Center.

Acts as the "AI Crowd Safety Operations Commander", transforming ML prediction
outputs and multi-factor simulation metrics into structured, operational crowd management strategies.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Load .env file
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass

# Groq SDK import
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    logger.warning("[GroqService] groq python package not installed.")


SYSTEM_PROMPT = """You are an expert crowd safety and operations commander.

Your job is to analyze crowd conditions and generate actionable recommendations that reduce congestion and improve public safety.

Always return JSON.

Consider:
- congestion probability
- occupancy
- queue length
- event phase
- venue type
- nearby alternatives
- safety risks

You MUST respond ONLY with a valid JSON object with the following schema:
{
  "risk_level": "LOW|MEDIUM|HIGH|CRITICAL",
  "recommended_action": "MONITOR|ALERT|REROUTE|EVACUATE",
  "crowd_diversion_percentage": 25,
  "staffing_recommendation": "Deploy N security guards / marshals to [Node Name]",
  "signage_recommendation": "Activate digital signage / guidance to alternate routes",
  "estimated_impact": "XX% reduction in congestion",
  "confidence": 91,
  "reasoning": "Clear, operational explanation of why this action was generated."
}"""


class GroqDecisionAgent:
    """
    AI Crowd Safety Operations Commander powered by Groq API.
    Provides real-time decision intelligence with rule-based fallback mode.
    """

    DEFAULT_MODEL = "llama-3.3-70b-versatile"
    MIN_INTERVAL_S = 2.0  # rate limit buffer

    def __init__(self, model: str = DEFAULT_MODEL, api_key: Optional[str] = None):
        self.model = model
        self.is_ready = False
        self.client: Optional[Groq] = None
        self._last_call_time = 0.0
        self._cached_decisions: Dict[str, dict] = {}
        self._call_count = 0
        self._error_count = 0

        resolved_key = api_key or os.environ.get("GROQ_API_KEY", "")
        if not resolved_key or resolved_key == "your_groq_api_key_here":
            logger.warning("[GroqService] No valid GROQ_API_KEY found. Operating in Fallback Mode.")
            return

        if not GROQ_AVAILABLE:
            logger.warning("[GroqService] Groq SDK missing. Operating in Fallback Mode.")
            return

        try:
            self.client = Groq(api_key=resolved_key)
            self.is_ready = True
            logger.info(f"[GroqService] ✓ Groq Decision Agent initialized (model={self.model})")
        except Exception as e:
            logger.error(f"[GroqService] Groq initialization error: {e}")

    # ------------------------------------------------------------------
    # Decision Intelligence Generator
    # ------------------------------------------------------------------

    def generate_decision(self, context: dict) -> dict:
        """
        Generate structured decision recommendation for a specific node.

        Context fields:
            node_id, node_name, node_type, venue_name, venue_type,
            predicted_risk_pct, crowd_pct, queue_length, inflow_rate,
            outflow_rate, event_phase, neighbor_pressure, trend
        """
        node_id = context.get("node_id", "unknown")

        if not self.is_ready or not self.client:
            return self._heuristic_fallback_decision(context)

        now = time.time()
        if now - self._last_call_time < self.MIN_INTERVAL_S and node_id in self._cached_decisions:
            return self._cached_decisions[node_id]

        user_prompt = f"""Analyze the following node state and issue an operational directive:

VENUE: {context.get('venue_name', 'Venue')} ({context.get('venue_type', 'stadium')})
EVENT PHASE: {context.get('event_phase', 'event')}
TARGET NODE: {context.get('node_name', node_id)} ({context.get('node_type', 'gate')})
METRICS:
- Predicted Congestion Risk (P_bottleneck): {context.get('predicted_risk_pct', 0):.1f}%
- Current Occupancy: {context.get('crowd_pct', 0):.1f}%
- Queue Length: {context.get('queue_length', 0):.0f} people
- Inflow Rate: {context.get('inflow_rate', 0):.1f} people/tick
- Outflow Rate: {context.get('outflow_rate', 0):.1f} people/tick
- Neighboring Pressure: {context.get('neighbor_pressure', 0):.1f}%
- Active Reroutes: {context.get('active_reroutes_count', 0)}

Return JSON adhering strictly to the system prompt schema."""

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=400,
                top_p=0.9,
            )

            raw_text = completion.choices[0].message.content.strip()
            parsed = self._parse_json(raw_text)

            if parsed and "risk_level" in parsed:
                parsed["fallback"] = False
                parsed["node_id"] = node_id
                self._cached_decisions[node_id] = parsed
                self._last_call_time = now
                self._call_count += 1
                return parsed

        except Exception as e:
            logger.warning(f"[GroqService] API call failed for {node_id}: {e}. Falling back.")
            self._error_count += 1

        fallback = self._heuristic_fallback_decision(context)
        self._cached_decisions[node_id] = fallback
        return fallback

    # ------------------------------------------------------------------
    # Alert Generator
    # ------------------------------------------------------------------

    def generate_alert(self, context: dict, decision: dict) -> dict:
        """
        Generate operational Human-in-the-Loop alert.
        """
        node_name = context.get("node_name", context.get("node_id", "Zone"))
        risk_level = decision.get("risk_level", "HIGH")
        occupancy = context.get("crowd_pct", 0)

        actions = []
        diversion = decision.get("crowd_diversion_percentage", 0)
        if diversion > 0:
            actions.append(f"Reroute {diversion:.0f}% of arrivals to alternate route")
        if decision.get("staffing_recommendation"):
            actions.append(decision["staffing_recommendation"])
        if decision.get("signage_recommendation"):
            actions.append(decision["signage_recommendation"])

        impact = decision.get("estimated_impact", "Significant congestion reduction")
        confidence = decision.get("confidence", 85)

        return {
            "severity": risk_level,
            "node_id": context.get("node_id", ""),
            "node_name": node_name,
            "message": f"{node_name} projected to reach {occupancy:.0f}% occupancy.",
            "actions": actions,
            "estimated_impact": impact,
            "confidence": confidence,
            "timestamp": time.time(),
            "fallback": decision.get("fallback", False),
        }

    # ------------------------------------------------------------------
    # Explanation Generator
    # ------------------------------------------------------------------

    def generate_explanation(self, context: dict, decision: dict) -> str:
        """
        Produce clear, human-readable operational reasoning sentence.
        """
        if decision.get("reasoning"):
            return decision["reasoning"]

        node_name = context.get("node_name", "Zone")
        risk_pct = context.get("predicted_risk_pct", 0)
        return (
            f"AI Commander identified {node_name} at {context.get('crowd_pct', 0):.0f}% capacity "
            f"with {risk_pct:.0f}% bottleneck probability. Action: {decision.get('recommended_action', 'REROUTE')}."
        )

    # ------------------------------------------------------------------
    # Fallback Mechanism (Rule-based)
    # ------------------------------------------------------------------

    def _heuristic_fallback_decision(self, context: dict) -> dict:
        """
        Safety Fallback Mode — Intelligent rules executed when Groq is unavailable.
        Returns JSON structure with 'fallback': True.
        """
        risk_score = context.get("predicted_risk_pct", 0) / 100.0
        crowd_pct = context.get("crowd_pct", 0) / 100.0
        node_name = context.get("node_name", "Zone")
        node_type = context.get("node_type", "gate")

        if risk_score >= 0.85 or crowd_pct >= 0.90:
            risk_level = "CRITICAL"
            action = "EVACUATE" if crowd_pct > 0.95 else "REROUTE"
            diversion = 35.0
            staffing = f"Deploy 4 security marshals to {node_name}"
            signage = f"Activate emergency overflow signage towards secondary corridors"
            impact = "40% congestion reduction & crowd pressure release"
            confidence = 88
        elif risk_score >= 0.65 or crowd_pct >= 0.75:
            risk_level = "HIGH"
            action = "REROUTE"
            diversion = 25.0
            staffing = f"Deploy 2 traffic marshals to {node_name}"
            signage = f"Update digital signage to divert incoming arrivals"
            impact = "25% reduction in peak queue buildup"
            confidence = 82
        elif risk_score >= 0.40 or crowd_pct >= 0.50:
            risk_level = "MEDIUM"
            action = "ALERT"
            diversion = 10.0
            staffing = f"Station 1 guard at {node_name} entrance"
            signage = f"Display alternate gate recommendation on info boards"
            impact = "15% wait time reduction"
            confidence = 75
        else:
            risk_level = "LOW"
            action = "MONITOR"
            diversion = 0.0
            staffing = "Routine monitoring"
            signage = "Standard guidance"
            impact = "Stable flow"
            confidence = 90

        return {
            "fallback": True,
            "risk_level": risk_level,
            "recommended_action": action,
            "crowd_diversion_percentage": diversion,
            "staffing_recommendation": staffing,
            "signage_recommendation": signage,
            "estimated_impact": impact,
            "confidence": confidence,
            "reasoning": f"[Fallback Engine] {node_name} evaluated at {crowd_pct*100:.0f}% occupancy with {risk_score*100:.0f}% bottleneck probability.",
        }

    # ------------------------------------------------------------------
    # Helper utilities
    # ------------------------------------------------------------------

    def _parse_json(self, text: str) -> Optional[dict]:
        """Safely extract JSON object from LLM response text."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(cleaned[start:end])
                except json.JSONDecodeError:
                    pass
        return None

    def get_stats(self) -> dict:
        return {
            "is_ready": self.is_ready,
            "model": self.model,
            "total_calls": self._call_count,
            "error_count": self._error_count,
            "active_cache_entries": len(self._cached_decisions),
        }
