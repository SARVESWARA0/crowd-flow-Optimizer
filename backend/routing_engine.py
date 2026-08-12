"""
routing_engine.py — Dijkstra + Cost-Function Route Planner
===========================================================
Computes optimal routes across the venue graph using a composite cost function:

    Cost(route) = α·Distance + β·Congestion + γ·WaitTime [+ δ·ReroutingCost]

Each component is independently normalized to [0,1] so weights α/β/γ are
directly comparable and interpretable to a judge/operator.

Key features:
  - Top-k candidate routes via Yen's K-Shortest Paths algorithm
  - Per-route cost decomposition for the explainability panel
  - Congestion factor uses exponential penalty above 0.7 capacity to model
    realistic human aversion to dense crowds
  - Thread-safe: all state is read-only from engine snapshot
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class RouteSegment:
    edge_id: str
    source: str
    target: str
    distance: float
    congestion_pct: float
    wait_time_s: float
    edge_capacity: float
    flow: float

@dataclass
class RouteOption:
    path: List[str]                       # node ID sequence
    segments: List[RouteSegment]
    # Raw component values (before weighting)
    total_distance_m: float
    avg_congestion_pct: float
    estimated_wait_s: float
    # Weighted cost components
    distance_cost: float
    congestion_cost: float
    wait_cost: float
    total_cost: float
    # Explanation fields
    cost_breakdown: Dict[str, float] = field(default_factory=dict)
    is_recommended: bool = False
    recommendation_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "total_distance_m": round(self.total_distance_m, 1),
            "avg_congestion_pct": round(self.avg_congestion_pct, 4),
            "estimated_wait_s": round(self.estimated_wait_s, 1),
            "distance_cost": round(self.distance_cost, 3),
            "congestion_cost": round(self.congestion_cost, 3),
            "wait_cost": round(self.wait_cost, 3),
            "total_cost": round(self.total_cost, 4),
            "cost_breakdown": {k: round(v, 3) for k, v in self.cost_breakdown.items()},
            "is_recommended": self.is_recommended,
            "recommendation_reason": self.recommendation_reason,
        }


@dataclass
class RerouteDecision:
    trigger_node_id: str
    trigger_reason: str
    predicted_risk: float
    lead_time_s: float                     # how many seconds before predicted bottleneck
    current_route: Optional[RouteOption]
    alternate_route: Optional[RouteOption]
    reroute_intensity: float               # fraction of arrivals to redirect (0–1)
    cost_saving_pct: float                 # (current_cost - alt_cost) / current_cost
    primary_edge_id: str
    alt_edge_id: str
    explanation: str                       # human-readable sentence

    def to_dict(self) -> dict:
        return {
            "trigger_node_id": self.trigger_node_id,
            "trigger_reason": self.trigger_reason,
            "predicted_risk": round(self.predicted_risk, 4),
            "lead_time_s": round(self.lead_time_s, 1),
            "current_route": self.current_route.to_dict() if self.current_route else None,
            "alternate_route": self.alternate_route.to_dict() if self.alternate_route else None,
            "reroute_intensity": round(self.reroute_intensity, 2),
            "cost_saving_pct": round(self.cost_saving_pct, 4),
            "primary_edge_id": self.primary_edge_id,
            "alt_edge_id": self.alt_edge_id,
            "explanation": self.explanation,
        }


# ---------------------------------------------------------------------------
# Routing engine
# ---------------------------------------------------------------------------

class RoutingEngine:
    """
    Dynamic route planner for the venue graph.

    The engine consumes a live snapshot of node/edge states from
    SimulationEngine and computes cost-optimal routes in real time.
    """

    # Normalisation constants (tuned to realistic stadium dims)
    MAX_ROUTE_DISTANCE_M = 800.0
    MAX_WAIT_TIME_S      = 120.0

    def __init__(
        self,
        graph: nx.DiGraph,
        edge_map: dict,
        alpha: float = 0.4,
        beta:  float = 0.4,
        gamma: float = 0.2,
        delta: float = 0.0,       # rerouting friction cost (stretch)
    ):
        self.graph    = graph
        self.edge_map = edge_map
        self.alpha    = alpha
        self.beta     = beta
        self.gamma    = gamma
        self.delta    = delta

    def update_weights(self, alpha: float, beta: float, gamma: float):
        """Hot-swap cost weights (for interactive slider support)."""
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma
        logger.info(f"[Router] Weights updated α={alpha} β={beta} γ={gamma}")

    # ------------------------------------------------------------------
    # Congestion penalty model
    # ------------------------------------------------------------------

    def _congestion_penalty(self, crowd_pct: float) -> float:
        """
        Exponential penalty above 70% capacity.
        Returns normalised [0, 1] penalty score.

        Below 0.70 → linear baseline
        0.70–0.90  → steep exponential rise
        Above 0.90 → near-maximal penalty (1.0)
        """
        if crowd_pct <= 0.0:
            return 0.0
        if crowd_pct < 0.70:
            return crowd_pct * 0.5        # gentle cost for uncongested
        # Exponential penalty zone
        excess = (crowd_pct - 0.70) / 0.30
        return min(0.35 + 0.65 * (math.exp(excess * 2.5) - 1) / (math.exp(2.5) - 1), 1.0)

    def _wait_time_estimate(self, node_crowd_pct: float, edge_capacity: float, flow: float) -> float:
        """
        Estimate wait time in seconds to traverse an edge into a congested node.
        Uses a simplified M/D/1 queue model.
        """
        if node_crowd_pct < 0.5 or edge_capacity <= 0:
            return 0.0
        utilisation = min(flow / edge_capacity, 0.99) if edge_capacity > 0 else 0.0
        # M/D/1 average wait: W = ρ / (2μ(1-ρ))
        mu = edge_capacity
        rho = utilisation
        if rho >= 1.0:
            return self.MAX_WAIT_TIME_S
        wait = rho / (2 * mu * (1 - rho)) * 60  # scale to seconds
        return min(wait, self.MAX_WAIT_TIME_S)

    # ------------------------------------------------------------------
    # Dynamic edge weight for Dijkstra
    # ------------------------------------------------------------------

    def _edge_weight(
        self,
        u: str,
        v: str,
        data: dict,
        node_states: Dict[str, dict],
        edge_states: Dict[str, dict],
    ) -> float:
        """
        Composite edge weight for path-finding.

        w(u,v) = α·D_norm + β·C_penalty + γ·W_norm
        """
        dist    = data.get("distance", 100.0)
        edge_id = data.get("edge_id", "").replace("_rev", "")

        dest_state = node_states.get(v, {})
        crowd_pct  = dest_state.get("crowd_pct", 0.0)

        edge_state = edge_states.get(edge_id, {})
        flow       = edge_state.get("flow", 0.0)
        cap        = data.get("capacity", 100.0)

        d_norm  = dist / self.MAX_ROUTE_DISTANCE_M
        c_pen   = self._congestion_penalty(crowd_pct)
        wait_s  = self._wait_time_estimate(crowd_pct, cap, flow)
        w_norm  = wait_s / self.MAX_WAIT_TIME_S

        return self.alpha * d_norm + self.beta * c_pen + self.gamma * w_norm + 1e-6

    # ------------------------------------------------------------------
    # Route computation
    # ------------------------------------------------------------------

    def _build_weighted_graph(
        self,
        node_states: Dict[str, dict],
        edge_states: Dict[str, dict],
        excluded_nodes: Optional[List[str]] = None,
    ) -> nx.DiGraph:
        """Build a copy of the graph with current dynamic weights."""
        G = nx.DiGraph()
        excluded = set(excluded_nodes or [])

        for u, v, data in self.graph.edges(data=True):
            if u in excluded or v in excluded:
                continue
            w = self._edge_weight(u, v, data, node_states, edge_states)
            G.add_edge(u, v, weight=w, **data)

        return G

    def _path_to_route_option(
        self,
        path: List[str],
        node_states: Dict[str, dict],
        edge_states: Dict[str, dict],
    ) -> RouteOption:
        """Convert a node-sequence path into a RouteOption with full cost breakdown."""
        segments: List[RouteSegment] = []
        total_dist   = 0.0
        congestions  = []
        waits        = []

        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge_data = self.graph.get_edge_data(u, v) or {}
            edge_id   = edge_data.get("edge_id", "").replace("_rev", "")
            dist      = edge_data.get("distance", 100.0)
            cap       = edge_data.get("capacity", 100.0)

            dest_state  = node_states.get(v, {})
            crowd_pct   = dest_state.get("crowd_pct", 0.0)
            est_state   = edge_states.get(edge_id, {})
            flow        = est_state.get("flow", 0.0)
            wait        = self._wait_time_estimate(crowd_pct, cap, flow)

            segments.append(RouteSegment(
                edge_id=edge_id, source=u, target=v,
                distance=dist, congestion_pct=crowd_pct,
                wait_time_s=wait, edge_capacity=cap, flow=flow,
            ))
            total_dist  += dist
            congestions.append(crowd_pct)
            waits.append(wait)

        avg_cong  = float(np.mean(congestions)) if congestions else 0.0
        total_wait = sum(waits)

        d_norm = min(total_dist / self.MAX_ROUTE_DISTANCE_M, 1.0)
        c_pen  = self._congestion_penalty(avg_cong)
        w_norm = min(total_wait / self.MAX_WAIT_TIME_S, 1.0)

        dist_cost  = self.alpha * d_norm
        cong_cost  = self.beta  * c_pen
        wait_cost  = self.gamma * w_norm
        total_cost = dist_cost + cong_cost + wait_cost

        breakdown = {
            f"α({self.alpha:.2f})·Distance":    dist_cost,
            f"β({self.beta:.2f})·Congestion":   cong_cost,
            f"γ({self.gamma:.2f})·WaitTime":    wait_cost,
            "total": total_cost,
        }

        return RouteOption(
            path=path,
            segments=segments,
            total_distance_m=total_dist,
            avg_congestion_pct=avg_cong,
            estimated_wait_s=total_wait,
            distance_cost=dist_cost,
            congestion_cost=cong_cost,
            wait_cost=wait_cost,
            total_cost=total_cost,
            cost_breakdown=breakdown,
        )

    def get_candidate_routes(
        self,
        source: str,
        destination: str,
        node_states: Dict[str, dict],
        edge_states: Dict[str, dict],
        k: int = 3,
        excluded_nodes: Optional[List[str]] = None,
    ) -> List[RouteOption]:
        """
        Compute top-k candidate routes sorted by total cost (ascending).
        Uses Yen's K-Shortest Paths on the dynamically-weighted graph.
        """
        G = self._build_weighted_graph(node_states, edge_states, excluded_nodes)

        try:
            paths = list(nx.shortest_simple_paths(G, source, destination, weight="weight"))[:k]
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            logger.warning(f"[Router] No path from {source} to {destination}")
            return []

        routes = [
            self._path_to_route_option(p, node_states, edge_states)
            for p in paths
        ]

        # Mark best route
        if routes:
            routes[0].is_recommended = True
            routes[0].recommendation_reason = (
                f"Lowest composite cost ({routes[0].total_cost:.3f}): "
                f"distance {routes[0].distance_cost:.3f}, "
                f"congestion {routes[0].congestion_cost:.3f}, "
                f"wait {routes[0].wait_cost:.3f}"
            )

        return routes

    def find_best_alternate(
        self,
        congested_node: str,
        destination: str,
        node_states: Dict[str, dict],
        edge_states: Dict[str, dict],
    ) -> Tuple[Optional[RouteOption], Optional[RouteOption]]:
        """
        Find the best alternate route that AVOIDS the congested node,
        and also compute the current (congested) route for comparison.
        Returns (current_route, alternate_route).
        """
        # Find entry gate nearest to congested_node as source proxy
        gate_nodes = [
            nid for nid, state in node_states.items()
            if state.get("type") == "gate"
        ]
        if not gate_nodes:
            return None, None

        # Use the most-loaded gate as the typical entry point
        source = max(gate_nodes, key=lambda g: node_states.get(g, {}).get("crowd_pct", 0.0))

        # Current route (through congested node)
        current_routes = self.get_candidate_routes(source, destination, node_states, edge_states, k=1)
        current = current_routes[0] if current_routes else None

        # Alternate route (excluding congested node)
        alt_routes = self.get_candidate_routes(
            source, destination, node_states, edge_states, k=1,
            excluded_nodes=[congested_node]
        )
        alternate = alt_routes[0] if alt_routes else None

        return current, alternate

    def compute_reroute_decision(
        self,
        trigger_node_id: str,
        predicted_risk: float,
        lead_time_s: float,
        destination: str,
        node_states: Dict[str, dict],
        edge_states: Dict[str, dict],
        reroute_intensity: float = 0.25,
        min_cost_saving: float = 0.05,
    ) -> Optional[RerouteDecision]:
        """
        Full reroute decision with explainability payload.
        Returns None if no meaningful improvement is found.
        """
        current, alternate = self.find_best_alternate(
            trigger_node_id, destination, node_states, edge_states
        )

        if not current or not alternate:
            return None

        cost_saving = (current.total_cost - alternate.total_cost) / max(current.total_cost, 1e-6)

        if cost_saving < min_cost_saving:
            logger.info(f"[Router] Reroute at {trigger_node_id} not beneficial (saving={cost_saving:.1%})")
            return None

        # Extract primary and alternate edge IDs from paths
        primary_edge  = self._first_edge_id(current.path)
        alt_edge      = self._first_edge_id(alternate.path)

        node_name = node_states.get(trigger_node_id, {}).get("name", trigger_node_id)
        alt_pct   = node_states.get(trigger_node_id, {}).get("crowd_pct", 0.0)

        explanation = (
            f"{node_name} is at {alt_pct:.0%} capacity with {predicted_risk:.0%} bottleneck risk "
            f"in {lead_time_s:.0f}s. Redirecting {reroute_intensity:.0%} of arrivals via "
            f"{' → '.join(alternate.path)} reduces route cost by {cost_saving:.1%} "
            f"(α·Dist {current.distance_cost:.3f}→{alternate.distance_cost:.3f}, "
            f"β·Cong {current.congestion_cost:.3f}→{alternate.congestion_cost:.3f}, "
            f"γ·Wait {current.wait_cost:.3f}→{alternate.wait_cost:.3f})."
        )

        return RerouteDecision(
            trigger_node_id=trigger_node_id,
            trigger_reason="ML predicted bottleneck" if predicted_risk > 0.5 else "Threshold exceeded",
            predicted_risk=predicted_risk,
            lead_time_s=lead_time_s,
            current_route=current,
            alternate_route=alternate,
            reroute_intensity=reroute_intensity,
            cost_saving_pct=cost_saving,
            primary_edge_id=primary_edge or "",
            alt_edge_id=alt_edge or "",
            explanation=explanation,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _first_edge_id(self, path: List[str]) -> Optional[str]:
        if len(path) < 2:
            return None
        data = self.graph.get_edge_data(path[0], path[1]) or {}
        return data.get("edge_id", "").replace("_rev", "")

    def get_edge_states_from_engine(self, edge_map: dict) -> Dict[str, dict]:
        """Convert engine edge_map to state dict for routing."""
        return {
            eid: {"flow": es.flow, "utilization": es.utilization}
            for eid, es in edge_map.items()
        }
