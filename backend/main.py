"""
main.py — FastAPI Application + WebSocket Server
=================================================
Exposes the simulation engine, optimizer, prediction engine, and
AI Decision Intelligence layer over a REST + WebSocket API.

WebSocket /ws/simulation pushes a full state snapshot every sim tick,
now including AI decisions, alerts, safety score, and predicted timelines.

Tick cadence: real-time wall-clock driven loop.
One sim tick = demo_speed_multiplier × real seconds (default: 60s per real second)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── local imports ──────────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent))

from engines.simulation_engine import SimulationEngine
from engines.routing_engine     import RoutingEngine
from engines.optimizer          import Optimizer
from engines.prediction_engine  import PredictionEngine
from decision_intelligence import DecisionIntelligence
from services.groq_service import GroqDecisionAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Globals (single-process demo server)
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
VENUE_DATA_PATH = BASE_DIR / "data/venue_data.json"
VENUES_DIR      = BASE_DIR / "data/venues"
MODEL_PATH      = BASE_DIR / "data/model.pkl"
TICK_INTERVAL_S = 0.25   # wall-clock seconds per sim tick (≈4 ticks/s real time)

_venue_data: dict = {}
_current_venue_id: str = "stadium"
_sim:        Optional[SimulationEngine] = None
_router:     Optional[RoutingEngine]    = None
_optimizer:  Optional[Optimizer]        = None
_predictor:  Optional[PredictionEngine] = None
_di:         Optional[DecisionIntelligence] = None
_groq_agent: Optional[GroqDecisionAgent] = None

_sim_running: bool = False
_sim_task:    Optional[asyncio.Task] = None
_ws_clients:  Set[WebSocket] = set()

# Current config (mutable via API)
_config = {
    "alpha":               0.4,
    "beta":                0.4,
    "gamma":               0.2,
    "congestion_threshold": 0.85,
    "reroute_intensity":   0.25,
    "enable_rerouting":    True,
    "use_ml":              True,
    "tick_interval_s":     TICK_INTERVAL_S,
    "demo_speed":          60,
}


# ---------------------------------------------------------------------------
# Venue discovery
# ---------------------------------------------------------------------------

def _discover_venues() -> List[dict]:
    """Scan data/venues/ for available venue presets."""
    venues = []
    if VENUES_DIR.exists():
        for f in sorted(VENUES_DIR.glob("*.json")):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                venue_info = data.get("venue", {})
                venues.append({
                    "id": venue_info.get("id", f.stem),
                    "name": venue_info.get("name", f.stem),
                    "type": venue_info.get("type", "unknown"),
                    "icon": venue_info.get("icon", "📍"),
                    "total_capacity": venue_info.get("total_capacity", 0),
                    "description": venue_info.get("description", ""),
                    "file": f.name,
                })
            except Exception as e:
                logger.warning(f"Failed to read venue file {f}: {e}")
    return venues


def _load_venue_data(venue_id: str) -> dict:
    """Load venue data JSON by ID."""
    venue_file = VENUES_DIR / f"{venue_id}.json"
    if venue_file.exists():
        with open(venue_file, "r", encoding="utf-8") as f:
            return json.load(f)
    # Fallback to default
    with open(VENUE_DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _venue_data, _sim, _router, _optimizer, _predictor, _di, _groq_agent, _current_venue_id

    logger.info("Loading venue data ...")

    # Try loading default venue
    if VENUES_DIR.exists() and (VENUES_DIR / "stadium.json").exists():
        _venue_data = _load_venue_data("stadium")
        _current_venue_id = "stadium"
    else:
        with open(VENUE_DATA_PATH, "r", encoding="utf-8") as f:
            _venue_data = json.load(f)
        _current_venue_id = "stadium"

    _predictor = PredictionEngine(
        model_path=str(MODEL_PATH),
        meta_path=str(MODEL_PATH.parent / "model_meta.json"),
    )

    # Initialize Groq Decision Agent
    _groq_agent = GroqDecisionAgent()
    if _groq_agent.is_ready:
        logger.info("Groq Decision Agent ready ✓")
    else:
        logger.info("Groq Decision Agent in fallback mode (no API key or groq package missing)")

    _di = DecisionIntelligence(groq_agent=_groq_agent)
    _rebuild_engine()
    logger.info("CrowdFlow AI Command Center ready ✓")
    yield
    # Shutdown
    if _sim_task and not _sim_task.done():
        _sim_task.cancel()
    logger.info("Server shut down cleanly.")


def _rebuild_engine():
    global _sim, _router, _optimizer
    cfg = _config
    _sim = SimulationEngine(
        venue_data=_venue_data,
        rng_seed=None,
        demo_speed=cfg["demo_speed"],
        enable_rerouting=cfg["enable_rerouting"],
    )
    _sim.alpha = cfg["alpha"]
    _sim.beta  = cfg["beta"]
    _sim.gamma = cfg["gamma"]

    _router = RoutingEngine(
        graph=_sim.graph,
        edge_map=_sim._edge_map,
        alpha=cfg["alpha"],
        beta=cfg["beta"],
        gamma=cfg["gamma"],
    )
    _optimizer = Optimizer(
        routing_engine=_router,
        trigger_threshold=cfg["congestion_threshold"],
        reroute_intensity=cfg["reroute_intensity"],
        use_ml=cfg["use_ml"],
        decision_intelligence=_di,
    )


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="CrowdFlow AI Command Center API",
    description="AI-Powered Predictive Crowd Intelligence & Dynamic Crowd Command Center",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


# ---------------------------------------------------------------------------
# WebSocket broadcast loop
# ---------------------------------------------------------------------------

async def _broadcast(data: dict):
    """Push JSON snapshot to all connected WebSocket clients."""
    if not _ws_clients:
        return
    payload = json.dumps(data)
    dead: Set[WebSocket] = set()
    for ws in list(_ws_clients):
        try:
            await ws.send_text(payload)
        except Exception:
            dead.add(ws)
    _ws_clients.difference_update(dead)


async def _simulation_loop():
    """Main async simulation loop. Ticks the engine and broadcasts state."""
    global _sim_running
    logger.info("Simulation loop started")

    while _sim_running:
        loop_start = time.monotonic()

        try:
            # 1. Tick simulation
            snapshot = _sim.tick()

            # 2. Run optimizer (predict → AI Decision Intelligence → decide → reroute)
            decisions = _optimizer.step(_sim, _predictor)

            # 3. Get risk summary
            feature_vectors = [_sim.get_feature_vector(nid) for nid in _sim.nodes]
            risk_summary    = _predictor.get_risk_summary(feature_vectors) if _predictor else {}

            # 4. Get AI Decision Intelligence outputs
            ai_decisions = _optimizer.get_ai_decisions()
            alerts       = _optimizer.get_alerts()
            safety_score = _optimizer.get_safety_score()

            # 5. Get predictive timelines for high-risk nodes
            predicted_timelines = {}
            if _predictor:
                for fv in feature_vectors:
                    nid = fv["node_id"]
                    if risk_summary.get("per_node", {}).get(nid, 0) > 0.4:
                        predicted_timelines[nid] = _predictor.predict_timeline(fv)

            # 6. Count congested zones
            congested_zones = sum(
                1 for n in snapshot.nodes if n.get("crowd_pct", 0) > 0.85
            )

            # 7. Build structured WebSocket payload
            payload = {
                "type": "tick",
                # Top-level backwards compatibility
                "tick":             snapshot.tick,
                "sim_time_s":       snapshot.sim_time_s,
                "phase":            snapshot.phase,
                "phase_elapsed_s":  snapshot.phase_elapsed_s,
                "nodes":            snapshot.nodes,
                "edges":            snapshot.edges,
                "agents":           snapshot.agents,
                "active_reroutes":  snapshot.active_reroutes,
                "metrics":          snapshot.metrics,
                "arrival_rate":     snapshot.arrival_rate,
                "risk_summary":     risk_summary,
                "recent_decisions": _optimizer.get_latest_decisions(5),
                "optimizer_stats":  _optimizer.get_stats(),
                "ai_decisions":       ai_decisions,
                "alerts":             alerts,
                "safety_score":       safety_score,
                "congested_zones":    congested_zones,
                "intervention_count": _optimizer.total_interventions,
                "crowd_redirected":   _optimizer.get_crowd_redirected(),
                "predicted_timelines": predicted_timelines,

                # Structured modular payload format
                "simulation": {
                    "tick": snapshot.tick,
                    "sim_time_s": snapshot.sim_time_s,
                    "phase": snapshot.phase,
                    "phase_elapsed_s": snapshot.phase_elapsed_s,
                    "nodes": snapshot.nodes,
                    "edges": snapshot.edges,
                    "agents": snapshot.agents,
                    "active_reroutes": snapshot.active_reroutes,
                    "metrics": snapshot.metrics,
                    "arrival_rate": snapshot.arrival_rate,
                },
                "prediction": {
                    "risk_summary": risk_summary,
                    "predicted_timelines": predicted_timelines,
                },
                "decision": {
                    "ai_decisions": ai_decisions,
                    "recent_decisions": _optimizer.get_latest_decisions(5),
                    "congested_zones": congested_zones,
                    "intervention_count": _optimizer.total_interventions,
                    "crowd_redirected": _optimizer.get_crowd_redirected(),
                },
                "explanation": {
                    "safety_score": safety_score,
                    "stats": _optimizer.get_stats(),
                },
                "groq_ready": _groq_agent.is_ready if _groq_agent else False,
            }

            await _broadcast(payload)

        except Exception as e:
            logger.error(f"Simulation loop error: {e}", exc_info=True)

        # Maintain tick cadence
        elapsed = time.monotonic() - loop_start
        sleep_s = max(0.0, _config["tick_interval_s"] - elapsed)
        await asyncio.sleep(sleep_s)

    logger.info("Simulation loop stopped")


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "sim_running": _sim_running,
        "model_ready": _predictor.is_ready if _predictor else False,
        "groq_ready": _groq_agent.is_ready if _groq_agent else False,
        "groq_model": _groq_agent.model if _groq_agent else None,
        "venue": _current_venue_id,
    }


@app.get("/api/venue")
async def get_venue():
    return JSONResponse(_venue_data)


@app.get("/api/venues")
async def list_venues():
    """List available venue presets."""
    venues = _discover_venues()
    return JSONResponse({
        "venues": venues,
        "current": _current_venue_id,
    })


class VenueLoadRequest(BaseModel):
    venue_id: str


@app.post("/venue/load")
@app.post("/api/venue/load")
async def load_venue(req: VenueLoadRequest):
    """Load a venue preset — resets simulation, reloads graph."""
    global _venue_data, _sim_running, _current_venue_id

    # Stop simulation if running
    if _sim_running:
        _sim_running = False
        await asyncio.sleep(0.3)

    try:
        _venue_data = _load_venue_data(req.venue_id)
        _current_venue_id = req.venue_id

        # Apply venue-specific config defaults
        venue_config = _venue_data.get("default_config", {})
        for key in ("alpha", "beta", "gamma", "congestion_threshold",
                     "reroute_intensity"):
            if key in venue_config:
                _config[key] = venue_config[key]

        _rebuild_engine()

        # Notify all WS clients about venue change
        await _broadcast({
            "type": "venue_changed",
            "venue": _venue_data,
            "config": _config,
            "venue_id": _current_venue_id,
        })

        logger.info(f"Venue loaded: {_current_venue_id} ({_venue_data.get('venue', {}).get('name', '?')})")
        return JSONResponse({
            "ok": True,
            "venue_id": _current_venue_id,
            "venue_name": _venue_data.get("venue", {}).get("name", "Unknown"),
            "config": _config,
        })
    except Exception as e:
        logger.error(f"Failed to load venue {req.venue_id}: {e}", exc_info=True)
        raise HTTPException(500, f"Failed to load venue: {e}")


@app.get("/api/config")
async def get_config():
    return JSONResponse(_config)


class ConfigUpdate(BaseModel):
    alpha:               Optional[float] = None
    beta:                Optional[float] = None
    gamma:               Optional[float] = None
    congestion_threshold: Optional[float] = None
    reroute_intensity:   Optional[float] = None
    enable_rerouting:    Optional[bool]  = None
    use_ml:              Optional[bool]  = None
    tick_interval_s:     Optional[float] = None


@app.post("/api/config")
async def update_config(update: ConfigUpdate):
    """Hot-update config (weights, thresholds). Effective immediately."""
    global _config
    data = update.model_dump(exclude_none=True)
    _config.update(data)

    # Propagate weight changes to running engines
    if _router and any(k in data for k in ("alpha", "beta", "gamma")):
        _router.update_weights(_config["alpha"], _config["beta"], _config["gamma"])
        _sim.alpha = _config["alpha"]
        _sim.beta  = _config["beta"]
        _sim.gamma = _config["gamma"]

    if _optimizer and "reroute_intensity" in data:
        _optimizer.reroute_intensity = _config["reroute_intensity"]
    if _optimizer and "congestion_threshold" in data:
        _optimizer.trigger_threshold = _config["congestion_threshold"]
    if _optimizer and "use_ml" in data:
        _optimizer.use_ml = _config["use_ml"]
    if _sim and "enable_rerouting" in data:
        _sim.enable_rerouting = _config["enable_rerouting"]

    return JSONResponse({"ok": True, "config": _config})


@app.post("/api/simulate/start")
async def start_simulation():
    global _sim_running, _sim_task
    if _sim_running:
        return JSONResponse({"ok": False, "message": "Already running"})
    _sim_running = True
    _sim_task = asyncio.create_task(_simulation_loop())
    return JSONResponse({"ok": True, "message": "Simulation started"})


@app.post("/api/simulate/stop")
async def stop_simulation():
    global _sim_running
    _sim_running = False
    return JSONResponse({"ok": True, "message": "Simulation stopping"})


@app.post("/api/simulate/reset")
async def reset_simulation():
    global _sim_running
    if _sim_running:
        _sim_running = False
        await asyncio.sleep(0.3)
    _rebuild_engine()
    return JSONResponse({"ok": True, "message": "Simulation reset"})


@app.get("/api/metrics")
async def get_metrics():
    if not _sim:
        raise HTTPException(503, "Simulator not initialised")
    return JSONResponse(_sim.compute_metrics())


@app.get("/api/model/info")
async def model_info():
    if not _predictor:
        return JSONResponse({"model_ready": False})
    return JSONResponse({
        "model_ready":         _predictor.is_ready,
        "meta":                _predictor.meta,
        "feature_importances": _predictor.feature_importances,
        "feature_columns":     _predictor.is_ready and list(getattr(_predictor.model, 'feature_names_in_', [])) or None,
    })


@app.get("/api/explanations")
async def get_explanations():
    """Get latest AI explanations for all nodes with decisions."""
    if not _optimizer:
        return JSONResponse({"explanations": []})

    ai_decisions = _optimizer.get_ai_decisions()
    return JSONResponse({
        "explanations": ai_decisions,
        "safety_score": _optimizer.get_safety_score(),
        "alerts": _optimizer.get_alerts(),
        "di_stats": _optimizer.di.get_stats() if _optimizer.di else {},
        "groq_ready": _groq_agent.is_ready if _groq_agent else False,
    })


# ---------------------------------------------------------------------------
# LLM Intelligence Agent endpoints
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str


@app.post("/api/ai/chat")
async def ai_chat(req: ChatRequest):
    """Send a message to the Groq Copilot with current sim context."""
    if not _groq_agent or not _groq_agent.is_ready:
        return JSONResponse({
            "ok": False,
            "response": "Groq Decision Agent is operating in fallback mode. Set GROQ_API_KEY in .env for real-time LLM interaction.",
        }, status_code=503)

    context = {
        "user_message": req.message,
        "venue_id": _current_venue_id,
        "phase": _sim.current_phase.value if _sim else "",
        "safety_score": _optimizer.get_safety_score() if _optimizer else 100,
    }

    # Generate decision/explanation via Groq
    decision = _groq_agent.generate_decision(context)

    return JSONResponse({
        "ok": True,
        "response": decision.get("reasoning", "Analysis completed."),
        "decision": decision,
        "model": _groq_agent.model,
    })


@app.get("/api/ai/status")
async def ai_status():
    """Get Groq LLM agent status and statistics."""
    if not _groq_agent:
        return JSONResponse({"is_ready": False, "reason": "Groq agent not initialized"})
    return JSONResponse(_groq_agent.get_stats())


@app.get("/api/ai/briefing")
async def ai_briefing():
    """Get latest AI decision status and statistics."""
    return JSONResponse({
        "groq_ready": _groq_agent.is_ready if _groq_agent else False,
        "model": _groq_agent.model if _groq_agent else None,
        "stats": _groq_agent.get_stats() if _groq_agent else {},
    })


@app.get("/api/ai/history")
async def ai_chat_history():
    """Get chat conversation history."""
    return JSONResponse({"history": []})


@app.post("/api/ai/clear")
async def ai_clear_chat():
    """Clear cached decisions."""
    if _groq_agent:
        _groq_agent._cached_decisions.clear()
    return JSONResponse({"ok": True})


@app.post("/api/counterfactual")
async def run_counterfactual(
    body: dict = Body(default={})
):
    """
    Dynamic Counterfactual Analysis Engine:
    Projects the current live scenario forward under two conditions:
    1. WITH AI Decision Intelligence & Dynamic Rerouting
    2. WITHOUT AI Intervention (Baseline pile-up scenario)
    
    Uses current live graph state, active weights (alpha, beta, gamma),
    ML predictions, and dynamic random seeds to reflect real-time updates.
    """
    import copy, random
    ticks = body.get("ticks", 600)
    MAX_TICKS = 1200
    ticks = min(ticks, MAX_TICKS)

    # Dynamic seed if not explicitly passed
    seed = body.get("seed")
    if seed is None or seed == 42:
        seed = random.randint(1000, 999999)

    logger.info(f"[Counterfactual] Running dynamic analysis ({ticks} ticks) with seed={seed} ...")

    vd = copy.deepcopy(_venue_data)

    results = {}
    for label, do_reroute in [("with_rerouting", True), ("without_rerouting", False)]:
        # Create simulation engine instance seeded for parity
        engine = SimulationEngine(vd, rng_seed=seed, enable_rerouting=do_reroute)
        
        # If live simulation is running, sync starting phase and crowd levels
        if _sim and _sim.tick_count > 0:
            engine.phase_idx = _sim.phase_idx
            engine.phase_elapsed = _sim.phase_elapsed
            for nid, live_node in _sim.nodes.items():
                if nid in engine.nodes:
                    engine.nodes[nid].crowd = live_node.crowd
                    engine.nodes[nid].queue = live_node.queue

        cf_di = None
        optimizer_cf = None
        if do_reroute:
            router_cf = RoutingEngine(
                engine.graph, engine._edge_map,
                alpha=_config["alpha"], beta=_config["beta"], gamma=_config["gamma"]
            )
            cf_di = DecisionIntelligence(groq_agent=_groq_agent)
            optimizer_cf = Optimizer(
                routing_engine=router_cf,
                trigger_threshold=_config["congestion_threshold"],
                reroute_intensity=_config["reroute_intensity"],
                use_ml=_config["use_ml"],
                decision_intelligence=cf_di,
            )

        timeline = []
        for t in range(ticks):
            snap = engine.tick()
            if do_reroute and optimizer_cf:
                optimizer_cf.step(engine, _predictor if _config["use_ml"] else None)

            # Compact per-tick record for comparison chart
            node_peaks = {n["id"]: n["crowd_pct"] for n in snap.nodes}
            critical_zones = sum(1 for n in snap.nodes if n["crowd_pct"] > 0.85)

            timeline.append({
                "tick":             t,
                "sim_time_s":       snap.sim_time_s,
                "phase":            snap.phase,
                "peak_congestion":  snap.metrics["peak_congestion_pct"],
                "avg_congestion":   snap.metrics["avg_congestion_pct"],
                "avg_wait_s":       snap.metrics["avg_wait_time_s"],
                "node_peaks":       node_peaks,
                "active_reroutes":  len(snap.active_reroutes),
                "total_entered":    snap.metrics["total_entered"],
                "critical_zones":   critical_zones,
            })

        results[label] = timeline

    # Calculate Summary Deltas
    with_peak    = max(t["peak_congestion"] for t in results["with_rerouting"])
    without_peak = max(t["peak_congestion"] for t in results["without_rerouting"])
    with_wait    = max(t["avg_wait_s"] for t in results["with_rerouting"])
    without_wait = max(t["avg_wait_s"] for t in results["without_rerouting"])
    with_crit    = max(t["critical_zones"] for t in results["with_rerouting"])
    without_crit = max(t["critical_zones"] for t in results["without_rerouting"])

    # Safety scores
    with_safety    = round(100 - with_peak * 50 - with_crit * 10, 1)
    without_safety = round(100 - without_peak * 50 - without_crit * 10, 1)

    summary = {
        "peak_congestion_reduction_pct": round(max(0.0, without_peak - with_peak), 4),
        "wait_time_reduction_s":         round(max(0.0, without_wait - with_wait), 2),
        "peak_with_rerouting":           round(with_peak, 4),
        "peak_without_rerouting":        round(without_peak, 4),
        "wait_with_rerouting_s":         round(with_wait, 2),
        "wait_without_rerouting_s":      round(without_wait, 2),
        "critical_zones_with":           with_crit,
        "critical_zones_without":        without_crit,
        "safety_score_with":             with_safety,
        "safety_score_without":          without_safety,
        "ticks_simulated":               ticks,
        "seed":                          seed,
        "dynamic_update":                True,
    }

    logger.info(f"[Counterfactual] Dynamic run complete. Peak reduction: {summary['peak_congestion_reduction_pct']:.2%}")
    return JSONResponse({"summary": summary, **results})


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@app.websocket("/ws/simulation")
async def ws_simulation(websocket: WebSocket):
    await websocket.accept()
    _ws_clients.add(websocket)
    logger.info(f"[WS] Client connected ({len(_ws_clients)} total)")

    # Send current venue graph immediately on connect
    await websocket.send_text(json.dumps({
        "type":  "init",
        "venue": _venue_data,
        "config": _config,
        "model_ready": _predictor.is_ready if _predictor else False,
        "groq_ready": _groq_agent.is_ready if _groq_agent else False,
        "groq_model": _groq_agent.model if _groq_agent else None,
        "venue_id": _current_venue_id,
        "available_venues": _discover_venues(),
    }))

    try:
        while True:
            # Keep connection alive, listen for client messages
            msg = await websocket.receive_text()
            data = json.loads(msg)
            if data.get("type") == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
            elif data.get("type") == "config_update":
                # Client can push config changes over WebSocket too
                for k, v in data.get("payload", {}).items():
                    if k in _config:
                        _config[k] = v
    except WebSocketDisconnect:
        _ws_clients.discard(websocket)
        logger.info(f"[WS] Client disconnected ({len(_ws_clients)} remaining)")
    except Exception as e:
        _ws_clients.discard(websocket)
        logger.warning(f"[WS] Client error: {e}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
