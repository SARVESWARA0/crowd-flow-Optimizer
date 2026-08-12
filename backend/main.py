"""
main.py — FastAPI Application + WebSocket Server
=================================================
Exposes the simulation engine, optimizer, and prediction engine
over a REST + WebSocket API.

WebSocket /ws/simulation pushes a full state snapshot every sim tick.
REST endpoints allow starting/stopping/resetting the simulation,
updating config, and triggering counterfactual runs.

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

from simulation_engine import SimulationEngine
from routing_engine     import RoutingEngine
from optimizer          import Optimizer
from prediction_engine  import PredictionEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Globals (single-process demo server)
# ---------------------------------------------------------------------------

VENUE_DATA_PATH = Path("data/venue_data.json")
MODEL_PATH      = Path("data/model.pkl")
TICK_INTERVAL_S = 0.25   # wall-clock seconds per sim tick (≈4 ticks/s real time)

_venue_data: dict = {}
_sim:        Optional[SimulationEngine] = None
_router:     Optional[RoutingEngine]    = None
_optimizer:  Optional[Optimizer]        = None
_predictor:  Optional[PredictionEngine] = None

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
# Startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _venue_data, _sim, _router, _optimizer, _predictor

    logger.info("Loading venue data ...")
    with open(VENUE_DATA_PATH, "r") as f:
        _venue_data = json.load(f)

    _predictor = PredictionEngine(
        model_path=str(MODEL_PATH),
        meta_path=str(MODEL_PATH.parent / "model_meta.json"),
    )

    _rebuild_engine()
    logger.info("CrowdFlow server ready ✓")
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
    )


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="CrowdFlow Optimiser API",
    description="Real-time predictive crowd flow optimisation engine",
    version="1.0.0",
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

            # 2. Run optimizer (predict → decide → reroute)
            decisions = _optimizer.step(_sim, _predictor)

            # 3. Get risk summary
            feature_vectors = [_sim.get_feature_vector(nid) for nid in _sim.nodes]
            risk_summary    = _predictor.get_risk_summary(feature_vectors) if _predictor else {}

            # 4. Build broadcast payload
            payload = {
                "type":             "tick",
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
    return {"status": "ok", "sim_running": _sim_running, "model_ready": _predictor.is_ready if _predictor else False}


@app.get("/api/venue")
async def get_venue():
    return JSONResponse(_venue_data)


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
        "feature_columns":     _predictor.is_ready and list(_predictor.model.feature_names_in_) if hasattr(_predictor, 'model') and hasattr(getattr(_predictor.model, 'named_steps', {}).get('clf', object()), 'feature_names_in_') else None,
    })


@app.post("/api/counterfactual")
async def run_counterfactual(
    body: dict = Body(default={"ticks": 600, "seed": 42})
):
    """
    Run the same scenario twice — with and without rerouting.
    Returns both timeline arrays for the comparison chart.
    This is the core 'proof of impact' feature.
    """
    ticks = body.get("ticks", 600)
    seed  = body.get("seed", 42)
    MAX_TICKS = 1200

    ticks = min(ticks, MAX_TICKS)
    logger.info(f"[Counterfactual] Running {ticks} ticks with seed={seed} ...")

    import copy
    vd = copy.deepcopy(_venue_data)

    results = {}
    for label, do_reroute in [("with_rerouting", True), ("without_rerouting", False)]:
        engine = SimulationEngine(vd, rng_seed=seed, enable_rerouting=do_reroute)

        if do_reroute:
            router_cf = RoutingEngine(
                engine.graph, engine._edge_map,
                alpha=_config["alpha"], beta=_config["beta"], gamma=_config["gamma"]
            )
            optimizer_cf = Optimizer(
                routing_engine=router_cf,
                trigger_threshold=_config["congestion_threshold"],
                reroute_intensity=_config["reroute_intensity"],
                use_ml=False,   # rule-based for speed in counterfactual
            )

        timeline = []
        for t in range(ticks):
            snap = engine.tick()
            if do_reroute:
                optimizer_cf.step(engine, None)  # rule-based, no ML

            # Compact per-tick record for the chart
            node_peaks = {n["id"]: n["crowd_pct"] for n in snap.nodes}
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
            })

        results[label] = timeline
        logger.info(f"[Counterfactual] {label} done. Peak: {max(t['peak_congestion'] for t in timeline):.2%}")

    # Summary delta
    with_peak    = max(t["peak_congestion"] for t in results["with_rerouting"])
    without_peak = max(t["peak_congestion"] for t in results["without_rerouting"])
    with_wait    = max(t["avg_wait_s"] for t in results["with_rerouting"])
    without_wait = max(t["avg_wait_s"] for t in results["without_rerouting"])

    summary = {
        "peak_congestion_reduction_pct": round(without_peak - with_peak, 4),
        "wait_time_reduction_s":         round(without_wait - with_wait, 2),
        "peak_with_rerouting":           round(with_peak, 4),
        "peak_without_rerouting":        round(without_peak, 4),
        "wait_with_rerouting_s":         round(with_wait, 2),
        "wait_without_rerouting_s":      round(without_wait, 2),
        "ticks_simulated":               ticks,
        "seed":                          seed,
    }

    logger.info(f"[Counterfactual] Summary: {summary}")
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
