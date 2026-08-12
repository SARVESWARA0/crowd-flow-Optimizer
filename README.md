# CrowdFlow AI — Predictive Crowd Optimisation Engine

> *We don't wait for congestion to happen. We predict it before it forms, reroute people before the bottleneck occurs — and we can **prove** the intervention worked with a before/after replay.*

---

## Architecture

```
INPUT (venue graph JSON + event schedule)
        │
        ▼
VENUE GRAPH (NetworkX DiGraph — 14 nodes, 20 edges)
        │
        ▼
FLOW SIMULATOR (macroscopic, network-flow per tick)
   ΔCrowd(node) = Inflow - Outflow
   Congestion backpressure sigmoid on edge flow
        │
        ├──► ML PREDICTOR (GradientBoostingClassifier)
        │    P(bottleneck in 60s) per node
        │          │
        ▼          ▼
OPTIMIZER (predict → decide → reroute with hysteresis)
   Cost(route) = α·Distance + β·Congestion + γ·WaitTime
        │
        ▼
WEBSOCKET BROADCAST → FRONTEND (Canvas map + Chart.js)
```

---

## Quick Start

```bash
# Install dependencies
cd backend
pip install -r requirements.txt

# (Optional) Train ML model — takes ~5 min for 200 runs
python train_model.py --runs 200

# Start server
python main.py

# Open frontend
# Navigate to: http://localhost:8000/app
# OR open frontend/index.html directly in browser
```

**Windows one-click:** double-click `start.bat`

---

## Project Structure

```
crowd_flow_o/
├── backend/
│   ├── main.py               # FastAPI + WebSocket server
│   ├── simulation_engine.py  # Macroscopic flow simulator
│   ├── routing_engine.py     # Dijkstra + cost decomposition
│   ├── optimizer.py          # Predict → decide → reroute loop
│   ├── prediction_engine.py  # ML inference (GBM)
│   ├── train_model.py        # Offline training pipeline
│   ├── requirements.txt
│   └── data/
│       ├── venue_data.json   # Stadium graph (14 nodes, 20 edges)
│       └── model.pkl         # Trained model (after training)
├── frontend/
│   ├── index.html            # Single-page dashboard
│   ├── style.css             # Dark glassmorphism design
│   └── app.js                # Canvas + WS + Chart.js
├── ML_DATASET_SPEC.md        # External dataset specification
└── start.bat                 # Windows one-click launcher
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/venue` | Venue graph definition |
| GET | `/api/config` | Current simulation config |
| POST | `/api/config` | Update config (α/β/γ sliders, thresholds) |
| POST | `/api/simulate/start` | Start simulation loop |
| POST | `/api/simulate/stop` | Pause simulation |
| POST | `/api/simulate/reset` | Reset to initial state |
| POST | `/api/counterfactual` | Run with/without comparison |
| GET | `/api/metrics` | Current metrics snapshot |
| GET | `/api/model/info` | ML model metadata + feature importances |
| WS | `/ws/simulation` | Real-time tick broadcast |

---

## Key Equations

```
ΔCrowd(node) = Inflow(node) - Outflow(node)

FutureCrowd_linear = CurrentCrowd + (Inflow - Outflow) × T   [baseline]

Cost(route) = α·Distance + β·Congestion + γ·WaitingTime

Reroute trigger: PredictedRisk > 0.72 AND AlternateRouteCost < CurrentRouteCost × 0.95
```

---

## ML Model

- **Algorithm:** `sklearn.ensemble.GradientBoostingClassifier` (200 estimators)
- **Features:** 14 (crowd state + 6 phase one-hot)
- **Label:** P(node exceeds 90% capacity within 60 ticks)
- **Training data:** Simulator-generated across 500 randomised scenarios
- **Fallback:** Linear projection baseline if model not trained

Generate ML training data: see [`ML_DATASET_SPEC.md`](ML_DATASET_SPEC.md)

---

## Pitch Narrative

1. Show Gate B climbing toward capacity during exit surge
2. ML predictor fires: *"93% bottleneck probability in 48 seconds"*
3. Optimizer reroutes 25% of arrivals to Gate C: cost decomposition visible
4. Counterfactual chart: peak congestion −18%, avg wait −32s
5. *"We don't wait for congestion — we prevent it and prove it."*
