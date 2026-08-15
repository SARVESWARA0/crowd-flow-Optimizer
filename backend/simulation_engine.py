"""
simulation_engine.py — Macroscopic Flow Simulator
===================================================
Implements network-flow-based crowd simulation.
People are treated as aggregate flow volumes across a venue graph (NOT per-agent physics).
A lightweight sampled set of visual agents is maintained for frontend rendering only.

Flow conservation per tick:
    ΔCrowd(node) = Σ Inflow(edges_in) - Σ Outflow(edges_out)

Edge flow is capacity-constrained with congestion backpressure:
    ActualFlow = min(Demand, EdgeCapacity) × CongestionFactor(dest_node)

Event phases drive arrival curves with Poisson-distributed bursts.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class EventPhase(str, Enum):
    PRE          = "pre"
    ENTRY_SURGE  = "entry_surge"
    EVENT        = "event"
    INTERVAL     = "interval"
    EXIT_SURGE   = "exit_surge"
    POST         = "post"

PHASE_ORDER = [
    EventPhase.PRE,
    EventPhase.ENTRY_SURGE,
    EventPhase.EVENT,
    EventPhase.INTERVAL,
    EventPhase.EXIT_SURGE,
    EventPhase.POST,
]


@dataclass
class NodeState:
    id: str
    name: str
    type: str
    capacity: int
    crowd: float = 0.0
    inflow: float = 0.0
    outflow: float = 0.0
    queue: float = 0.0
    position: Dict = field(default_factory=dict)
    zone: str = "internal"

    @property
    def crowd_pct(self) -> float:
        return min(self.crowd / self.capacity, 1.0) if self.capacity > 0 else 0.0

    @property
    def available_capacity(self) -> float:
        return max(0.0, self.capacity - self.crowd)

    @property
    def congestion_severity(self) -> str:
        """🟢 / 🟡 / 🔴"""
        pct = self.crowd_pct
        if pct < 0.60:
            return "green"
        elif pct < 0.85:
            return "yellow"
        else:
            return "red"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "capacity": self.capacity,
            "crowd": round(self.crowd, 2),
            "crowd_pct": round(self.crowd_pct, 4),
            "inflow": round(self.inflow, 2),
            "outflow": round(self.outflow, 2),
            "queue": round(self.queue, 2),
            "position": self.position,
            "zone": self.zone,
            "congestion_severity": self.congestion_severity,
            "available_capacity": round(self.available_capacity, 2),
        }


@dataclass
class EdgeState:
    id: str
    source: str
    target: str
    capacity: float
    distance: float
    bidirectional: bool
    type: str
    flow: float = 0.0
    utilization: float = 0.0
    rerouted: bool = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "target": self.target,
            "capacity": self.capacity,
            "distance": self.distance,
            "bidirectional": self.bidirectional,
            "type": self.type,
            "flow": round(self.flow, 2),
            "utilization": round(self.utilization, 4),
            "rerouted": self.rerouted,
        }


@dataclass
class VisualAgent:
    """Lightweight sampled dot for frontend rendering — NOT physics-simulated."""
    id: int
    x: float
    y: float
    target_x: float
    target_y: float
    speed: float
    node_id: str

    def to_dict(self) -> dict:
        return {"id": self.id, "x": round(self.x, 1), "y": round(self.y, 1), "node_id": self.node_id}


@dataclass
class SimulationSnapshot:
    tick: int
    sim_time_s: float
    wall_time: float
    phase: str
    phase_elapsed_s: float
    nodes: List[dict]
    edges: List[dict]
    agents: List[dict]
    active_reroutes: List[dict]
    metrics: dict
    arrival_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Simulator core
# ---------------------------------------------------------------------------

class SimulationEngine:
    """
    Macroscopic network-flow crowd simulator.

    Usage:
        engine = SimulationEngine.from_json("data/venue_data.json")
        engine.reset()
        for _ in range(600):
            snapshot = engine.tick()
            # broadcast snapshot via WebSocket
    """

    MAX_VISUAL_AGENTS = 400

    def __init__(
        self,
        venue_data: dict,
        rng_seed: Optional[int] = None,
        demo_speed: int = 60,
        enable_rerouting: bool = True,
    ):
        self.venue_data = venue_data
        self.rng = random.Random(rng_seed)
        self.np_rng = np.random.default_rng(rng_seed)
        self.demo_speed = demo_speed      # simulated seconds per wall-clock second
        self.enable_rerouting = enable_rerouting

        cfg = venue_data.get("default_config", {})
        self.alpha = cfg.get("alpha", 0.4)
        self.beta  = cfg.get("beta",  0.4)
        self.gamma = cfg.get("gamma", 0.2)
        self.congestion_threshold  = cfg.get("congestion_threshold", 0.85)
        self.reroute_hysteresis    = cfg.get("reroute_hysteresis",   0.70)
        self.reroute_intensity     = cfg.get("reroute_intensity",    0.25)
        self.prediction_horizon    = cfg.get("bottleneck_prediction_horizon_s", 60)

        self._build_graph()
        self.reset()

    @classmethod
    def from_json(cls, path: str, **kwargs) -> "SimulationEngine":
        with open(path, "r") as f:
            data = json.load(f)
        return cls(data, **kwargs)

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self):
        self.graph = nx.DiGraph()
        for node in self.venue_data["nodes"]:
            self.graph.add_node(node["id"], **node)

        self._edge_map: Dict[str, EdgeState] = {}
        for e in self.venue_data["edges"]:
            self._edge_map[e["id"]] = EdgeState(
                id=e["id"], source=e["source"], target=e["target"],
                capacity=e["capacity"], distance=e["distance"],
                bidirectional=e["bidirectional"], type=e["type"]
            )
            self.graph.add_edge(e["source"], e["target"],
                edge_id=e["id"], capacity=e["capacity"], distance=e["distance"])
            if e["bidirectional"]:
                rev_id = e["id"] + "_rev"
                self.graph.add_edge(e["target"], e["source"],
                    edge_id=rev_id, capacity=e["capacity"], distance=e["distance"])

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self):
        self.tick_count   = 0
        self.sim_time_s   = 0.0
        self.phase_idx    = 0
        self.phase_elapsed = 0.0
        self._total_entered  = 0.0
        self._total_exited   = 0.0
        self._peak_congestion = 0.0
        self._reroute_events: List[dict] = []

        # Node states
        self.nodes: Dict[str, NodeState] = {}
        for n in self.venue_data["nodes"]:
            self.nodes[n["id"]] = NodeState(
                id=n["id"], name=n["name"], type=n["type"],
                capacity=n["capacity"], position=n.get("position", {}),
                zone=n.get("zone", "internal")
            )

        # Edge states reset
        for es in self._edge_map.values():
            es.flow = 0.0
            es.utilization = 0.0
            es.rerouted = False

        # Visual agents
        self._visual_agents: List[VisualAgent] = []
        self._agent_counter = 0

        # Active reroutes: {node_id: {alt_edge_id, intensity, start_tick}}
        self._active_reroutes: Dict[str, dict] = {}

        # Phase durations
        self._phase_durations = {
            p: self.venue_data["event_phases"][p]["duration_s"]
            for p in [ph.value for ph in PHASE_ORDER]
        }
        self._phase_arrivals = {
            p: self.venue_data["event_phases"][p]["arrival_multiplier"]
            for p in [ph.value for ph in PHASE_ORDER]
        }

        # History for metrics / training data
        self.history: List[dict] = []

    # ------------------------------------------------------------------
    # Phase management
    # ------------------------------------------------------------------

    @property
    def current_phase(self) -> EventPhase:
        return PHASE_ORDER[min(self.phase_idx, len(PHASE_ORDER) - 1)]

    def _advance_phase(self):
        if self.phase_idx < len(PHASE_ORDER) - 1:
            self.phase_idx += 1
            self.phase_elapsed = 0.0
            logger.info(f"[tick={self.tick_count}] Phase → {self.current_phase.value}")

    def _compute_arrival_rate(self) -> float:
        """People/second arriving at all gates, modulated by phase."""
        phase = self.current_phase.value
        base_rate = 25.0  # people/second at full event
        multiplier = self._phase_arrivals.get(phase, 0.0)
        # Add Poisson-like noise during surge phases
        if phase in ("entry_surge", "interval"):
            noise = self.np_rng.poisson(lam=multiplier * base_rate * 0.15)
            return multiplier * base_rate + noise
        elif phase == "exit_surge":
            return base_rate * 1.8  # exits faster than entries
        return multiplier * base_rate

    # ------------------------------------------------------------------
    # Flow simulation core
    # ------------------------------------------------------------------

    def _congestion_factor(self, node_id: str) -> float:
        """
        Flow reduction factor based on destination node congestion.
        Smooth sigmoid: factor = 1.0 at 0% capacity, → 0 near 100%.
        """
        pct = self.nodes[node_id].crowd_pct
        # Sigmoid-based: full flow below 60%, steep drop after 80%
        if pct < 0.6:
            return 1.0
        elif pct < 1.0:
            return max(0.0, 1.0 - ((pct - 0.6) / 0.4) ** 1.5)
        return 0.0

    def _distribute_arrivals(self, total_arrivals: float):
        """Distribute external arrivals across gate nodes, weighted by capacity."""
        gate_nodes = [n for n in self.nodes.values() if n.type == "gate"]
        if not gate_nodes:
            return
        total_cap = sum(n.capacity for n in gate_nodes)
        for node in gate_nodes:
            weight = node.capacity / total_cap
            arrivals = total_arrivals * weight
            node.crowd = min(node.crowd + arrivals, node.capacity)
            node.inflow += arrivals
            self._total_entered += arrivals

    def _compute_edge_flows(self) -> Dict[str, Dict[str, float]]:
        """
        Compute flow along each directed edge for this tick.
        Flow demand is proportional to source node crowd.
        Returns: {edge_key: flow_value}
        """
        flows: Dict[str, float] = {}
        phase = self.current_phase.value

        for u, v, data in self.graph.edges(data=True):
            edge_id = data.get("edge_id", "")
            cap = data.get("capacity", 0.0)

            source_node = self.nodes.get(u)
            dest_node   = self.nodes.get(v)
            if not source_node or not dest_node:
                continue

            # Demand: proportion of source crowd wants to flow to this neighbour
            out_degree = max(self.graph.out_degree(u), 1)
            demand = (source_node.crowd / out_degree) * 0.1  # 10% turnover per tick

            # Phase-aware flow: during exit surge, stands push outward
            if phase == "exit_surge" and source_node.type == "stand":
                demand *= 3.0
            elif phase in ("entry_surge", "interval") and dest_node.type in ("stand", "concourse"):
                demand *= 1.3

            # Congestion backpressure from destination
            cf = self._congestion_factor(v)
            actual_flow = min(demand, cap) * cf

            flows[edge_id] = actual_flow
        return flows

    def _apply_rerouting_modifier(self, flows: Dict[str, float]) -> Dict[str, float]:
        """Redirect a % of flow away from congested nodes to alternate routes."""
        if not self.enable_rerouting or not self._active_reroutes:
            return flows

        modified = dict(flows)
        for node_id, reroute_info in self._active_reroutes.items():
            alt_edge = reroute_info.get("alt_edge_id")
            intensity = reroute_info.get("intensity", self.reroute_intensity)
            primary_edge = reroute_info.get("primary_edge_id")

            if primary_edge and primary_edge in modified and alt_edge and alt_edge in modified:
                diverted = modified[primary_edge] * intensity
                modified[primary_edge] -= diverted
                modified[alt_edge]     += diverted

        return modified

    def _update_node_states(self, flows: Dict[str, float]):
        """Apply computed flows: update crowd counts, inflow, outflow, queue."""
        # Reset per-tick inflow/outflow
        for node in self.nodes.values():
            node.inflow  = 0.0
            node.outflow = 0.0

        # Apply edges
        for u, v, data in self.graph.edges(data=True):
            edge_id = data.get("edge_id", "")
            flow = flows.get(edge_id, 0.0)
            if flow <= 0:
                continue

            src = self.nodes.get(u)
            dst = self.nodes.get(v)
            if not src or not dst:
                continue

            # Don't drain more than available
            actual = min(flow, src.crowd)
            src.crowd   -= actual
            dst.crowd    = min(dst.crowd + actual, dst.capacity * 1.05)  # slight overrun → queue
            src.outflow += actual
            dst.inflow  += actual

            # Queue builds when destination is over capacity
            if dst.crowd > dst.capacity:
                overflow = dst.crowd - dst.capacity
                dst.queue  += overflow
                dst.crowd   = float(dst.capacity)
                src.crowd  += overflow * 0.5  # push back half

            # Update edge state
            edge_key = edge_id.replace("_rev", "")
            if edge_key in self._edge_map:
                es = self._edge_map[edge_key]
                es.flow = actual
                es.utilization = actual / es.capacity if es.capacity > 0 else 0.0

        # Exits: stands drain to exits during exit_surge
        phase = self.current_phase.value
        if phase in ("exit_surge", "post"):
            for node in self.nodes.values():
                if node.type in ("exit",):
                    exited = min(node.crowd, node.capacity * 0.3)
                    node.crowd -= exited
                    node.outflow += exited
                    self._total_exited += exited

        # Decay queues slowly
        for node in self.nodes.values():
            node.queue = max(0.0, node.queue * 0.95)
            node.crowd  = max(0.0, node.crowd)

    # ------------------------------------------------------------------
    # Visual agents (cosmetic only)
    # ------------------------------------------------------------------

    def _update_visual_agents(self):
        """Spawn/remove visual dots proportional to node crowds, move them."""
        # Target: maintain ~N dots, proportional to node crowds
        target_total = min(self.MAX_VISUAL_AGENTS, int(sum(n.crowd for n in self.nodes.values()) / 50))

        # Spawn new agents for busy nodes
        for node in self.nodes.values():
            if len(self._visual_agents) >= target_total:
                break
            target_agents_here = int((node.crowd / max(sum(n.crowd for n in self.nodes.values()), 1)) * target_total)
            current_here = sum(1 for a in self._visual_agents if a.node_id == node.id)
            to_spawn = max(0, target_agents_here - current_here)
            px = node.position.get("x", 400)
            py = node.position.get("y", 300)
            for _ in range(min(to_spawn, 5)):
                agent = VisualAgent(
                    id=self._agent_counter,
                    x=px + self.rng.uniform(-20, 20),
                    y=py + self.rng.uniform(-20, 20),
                    target_x=px + self.rng.uniform(-30, 30),
                    target_y=py + self.rng.uniform(-30, 30),
                    speed=self.rng.uniform(0.4, 1.2),
                    node_id=node.id,
                )
                self._visual_agents.append(agent)
                self._agent_counter += 1

        # Move existing agents toward targets
        for agent in self._visual_agents:
            dx = agent.target_x - agent.x
            dy = agent.target_y - agent.y
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < 1.0:
                node = self.nodes.get(agent.node_id)
                if node:
                    cx = node.position.get("x", 400)
                    cy = node.position.get("y", 300)
                    agent.target_x = cx + self.rng.uniform(-30, 30)
                    agent.target_y = cy + self.rng.uniform(-30, 30)
            else:
                agent.x += (dx / dist) * agent.speed
                agent.y += (dy / dist) * agent.speed

        # Cull excess agents from uncrowded nodes
        if len(self._visual_agents) > target_total + 20:
            uncrowded_agents = [a for a in self._visual_agents if self.nodes[a.node_id].crowd_pct < 0.2]
            for a in uncrowded_agents[:10]:
                self._visual_agents.remove(a)

    # ------------------------------------------------------------------
    # Metrics computation
    # ------------------------------------------------------------------

    def compute_metrics(self) -> dict:
        crowds = [n.crowd_pct for n in self.nodes.values()]
        peak   = max(crowds) if crowds else 0.0
        avg    = sum(crowds) / len(crowds) if crowds else 0.0
        self._peak_congestion = max(self._peak_congestion, peak)

        # Estimated avg wait time from queue lengths
        total_queue = sum(n.queue for n in self.nodes.values())
        avg_outflow = sum(n.outflow for n in self.nodes.values())
        avg_wait = (total_queue / avg_outflow) if avg_outflow > 0 else 0.0

        # Linear baseline prediction (for comparison)
        linear_preds = {}
        for node in self.nodes.values():
            net = node.inflow - node.outflow
            future_crowd = node.crowd + net * self.prediction_horizon
            linear_preds[node.id] = min(future_crowd / node.capacity, 1.0) if node.capacity > 0 else 0.0

        return {
            "peak_congestion_pct":    round(peak, 4),
            "avg_congestion_pct":     round(avg, 4),
            "session_peak_pct":       round(self._peak_congestion, 4),
            "total_entered":          round(self._total_entered, 0),
            "total_exited":           round(self._total_exited, 0),
            "avg_wait_time_s":        round(avg_wait, 2),
            "active_reroute_count":   len(self._active_reroutes),
            "total_reroute_events":   len(self._reroute_events),
            "linear_future_peaks":    linear_preds,
            "phase":                  self.current_phase.value,
        }

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------

    def tick(self) -> SimulationSnapshot:
        """Advance simulation by one tick. Returns full snapshot."""
        tick_dt = 1.0  # simulated seconds per tick (wall-clock mapping is handled externally)

        # --- Phase advancement ---
        phase_dur = self._phase_durations.get(self.current_phase.value, 999999)
        self.phase_elapsed += tick_dt
        if self.phase_elapsed >= phase_dur:
            self._advance_phase()

        # --- Arrival distribution ---
        arrival_rate = self._compute_arrival_rate()
        arrivals_this_tick = self.np_rng.poisson(lam=max(arrival_rate, 0))
        self._distribute_arrivals(arrivals_this_tick)

        # --- Flow computation ---
        flows = self._compute_edge_flows()
        flows = self._apply_rerouting_modifier(flows)
        self._update_node_states(flows)

        # --- Visual agents ---
        self._update_visual_agents()

        # --- Metrics ---
        metrics = self.compute_metrics()

        # --- History snapshot (for training data generation) ---
        state_snapshot = {
            "tick": self.tick_count,
            "phase": self.current_phase.value,
            "phase_elapsed_s": self.phase_elapsed,
            "node_states": {nid: {
                "crowd": n.crowd, "capacity": n.capacity,
                "crowd_pct": n.crowd_pct, "inflow": n.inflow,
                "outflow": n.outflow, "queue": n.queue,
            } for nid, n in self.nodes.items()},
            "metrics": metrics,
        }
        self.history.append(state_snapshot)

        # Trim history to keep memory bounded
        if len(self.history) > 10000:
            self.history = self.history[-5000:]

        self.tick_count += 1
        self.sim_time_s += tick_dt

        return SimulationSnapshot(
            tick=self.tick_count,
            sim_time_s=self.sim_time_s,
            wall_time=time.time(),
            phase=self.current_phase.value,
            phase_elapsed_s=self.phase_elapsed,
            nodes=[n.to_dict() for n in self.nodes.values()],
            edges=[e.to_dict() for e in self._edge_map.values()],
            agents=[a.to_dict() for a in self._visual_agents],
            active_reroutes=list(self._active_reroutes.values()),
            metrics=metrics,
            arrival_rate=round(arrival_rate, 2),
        )

    def run_n_ticks(self, n: int) -> List[SimulationSnapshot]:
        """Run N ticks and return all snapshots. Used for training data generation."""
        return [self.tick() for _ in range(n)]

    # ------------------------------------------------------------------
    # Rerouting interface (called by optimizer)
    # ------------------------------------------------------------------

    def apply_reroute(self, node_id: str, primary_edge_id: str,
                      alt_edge_id: str, intensity: float, explanation: dict):
        self._active_reroutes[node_id] = {
            "node_id": node_id,
            "primary_edge_id": primary_edge_id,
            "alt_edge_id": alt_edge_id,
            "intensity": intensity,
            "start_tick": self.tick_count,
            "explanation": explanation,
        }
        if alt_edge_id in self._edge_map:
            self._edge_map[alt_edge_id].rerouted = True
        self._reroute_events.append({
            "tick": self.tick_count,
            "sim_time_s": self.sim_time_s,
            "node_id": node_id,
            "intensity": intensity,
        })
        logger.info(f"[Reroute] Applied at {node_id}: {primary_edge_id} → {alt_edge_id} ({intensity:.0%})")

    def cancel_reroute(self, node_id: str):
        if node_id in self._active_reroutes:
            rr = self._active_reroutes.pop(node_id)
            if rr["alt_edge_id"] in self._edge_map:
                self._edge_map[rr["alt_edge_id"]].rerouted = False
            logger.info(f"[Reroute] Cancelled at {node_id}")

    def get_feature_vector(self, node_id: str) -> dict:
        """
        Extract ML feature vector for a single node at current tick.
        Matches the feature spec in prediction_engine.py.
        """
        node = self.nodes[node_id]
        neighbors = list(self.graph.predecessors(node_id)) + list(self.graph.successors(node_id))
        neighbor_densities = [self.nodes[n].crowd_pct for n in neighbors if n in self.nodes]
        avg_neighbor_density = float(np.mean(neighbor_densities)) if neighbor_densities else 0.0

        phase_one_hot = {p.value: 0 for p in EventPhase}
        phase_one_hot[self.current_phase.value] = 1

        return {
            "node_id": node_id,
            "current_crowd": node.crowd,
            "capacity": node.capacity,
            "crowd_pct": node.crowd_pct,
            "inflow_rate": node.inflow,
            "outflow_rate": node.outflow,
            "queue_length": node.queue,
            "avg_neighbor_density": avg_neighbor_density,
            "phase_pre":         phase_one_hot["pre"],
            "phase_entry_surge": phase_one_hot["entry_surge"],
            "phase_event":       phase_one_hot["event"],
            "phase_interval":    phase_one_hot["interval"],
            "phase_exit_surge":  phase_one_hot["exit_surge"],
            "phase_post":        phase_one_hot["post"],
            "minutes_since_phase_start": self.phase_elapsed / 60.0,
            "tick": self.tick_count,
        }
