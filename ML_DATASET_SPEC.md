# ML Training Dataset Specification
# CrowdFlow Optimiser — Congestion Risk Predictor

## Overview
This document specifies the exact format for an **externally-generated** training dataset
that can be used to supplement (or replace) the simulator-generated training data.

The trained model predicts:
> **P(bottleneck within next 60 seconds) per venue node**

Binary classification: label `1` if node crowd exceeds **90% of capacity** within 60 ticks.

---

## File Format
**CSV** — one row = one (node, tick) observation.

### Required columns (15 features + 1 label):

| Column | Type | Range | Description |
|--------|------|--------|-------------|
| `current_crowd` | float | [0, capacity] | People currently at this node |
| `capacity` | int | [500, 18000] | Max design capacity of the node |
| `crowd_pct` | float | [0.0, 1.0] | `current_crowd / capacity` |
| `inflow_rate` | float | [0, 500] | People/tick entering this node |
| `outflow_rate` | float | [0, 500] | People/tick leaving this node |
| `queue_length` | float | [0, 1000] | Overflow queue accumulation |
| `avg_neighbor_density` | float | [0.0, 1.0] | Mean crowd_pct of adjacent nodes |
| `minutes_since_phase_start` | float | [0, 90] | Minutes elapsed in current event phase |
| `phase_pre` | int | {0,1} | One-hot: pre-event phase |
| `phase_entry_surge` | int | {0,1} | One-hot: entry surge phase |
| `phase_event` | int | {0,1} | One-hot: main event phase |
| `phase_interval` | int | {0,1} | One-hot: interval phase |
| `phase_exit_surge` | int | {0,1} | One-hot: exit surge phase |
| `phase_post` | int | {0,1} | One-hot: post-event phase |
| `did_exceed_threshold` | int | {0,1} | **LABEL**: did crowd_pct exceed 0.90 within 60 ticks? |

### Optional metadata columns (ignored by model, useful for analysis):

| Column | Type | Description |
|--------|------|-------------|
| `node_id` | str | e.g. `GATE_B`, `CONCOURSE_E` |
| `node_type` | str | `gate`, `concourse`, `junction`, `stand`, `vip`, `exit` |
| `tick` | int | Simulation tick number |
| `scenario_id` | int | Which simulation run (for cross-validation grouping) |

---

## Generation Instructions

Generate rows representing diverse crowd scenarios at a large stadium venue
(capacity ~40,000) across a full event lifecycle. Ensure coverage of:

### 1. Event Phases (exactly one phase column = 1 per row)
Distribute rows across all 6 phases:
- `pre`: 15% of rows — low crowd, gradual buildup
- `entry_surge`: 20% — rapid inflow, gates under pressure
- `event`: 25% — stable high occupancy in stands
- `interval`: 15% — burst at concourses (food/toilets)
- `exit_surge`: 20% — rapid outflow from stands to gates
- `post`: 5% — tail-off

### 2. Node Types and Realistic Ranges

**Gates** (`GATE_A/B/C/D`): capacity 2000–3000
- Entry surge: `crowd_pct` 0.4–1.0, `inflow_rate` 80–160, `outflow_rate` 30–80
- Exit surge: `crowd_pct` 0.5–1.0, `inflow_rate` 10–40, `outflow_rate` 100–200

**Concourses** (`CONCOURSE_N/E/S/W`): capacity 3500–5000
- Event phase: `crowd_pct` 0.3–0.7
- Interval: `crowd_pct` 0.5–0.95, `inflow_rate` 150–350

**Junctions** (`JUNCTION_NE/SW`): capacity 2000
- Throughput nodes: `crowd_pct` typically 0.2–0.6, spikes to 0.9 during surges

**Stands** (`STAND_LOWER/UPPER`): capacity 14000–18000
- Event: `crowd_pct` 0.85–0.99 (near full)
- Exit surge: rapid drain, `outflow_rate` 500–1200

### 3. Label Distribution
Target: **20–30% positive labels** (did_exceed_threshold = 1)
To ensure balance:
- Positive cases: include scenarios where a node is at 0.70–0.89 crowd_pct
  with high net inflow (`inflow_rate - outflow_rate > 50`) → will exceed 0.90 in 60s
- Negative cases: nodes below 0.60 crowd_pct or with net outflow

### 4. Realistic Correlations to Embed
- `avg_neighbor_density` should be correlated with `crowd_pct` (0.6–0.9 correlation)
- `queue_length` should be near 0 when `crowd_pct < 0.80`, spike above 0.85
- `inflow_rate` should be highest during `entry_surge` and `exit_surge` for gates
- `outflow_rate` should spike during `exit_surge` for stands

### 5. Edge Cases to Include (important for ML robustness)
- Gate closure scenarios: `inflow_rate` drops suddenly to near 0
- Cascading congestion: high `avg_neighbor_density` + moderate `crowd_pct`
  → still positive label because neighbors will push flow in
- Recovery scenarios: `crowd_pct` = 0.90+ but `outflow_rate >> inflow_rate` → negative label

---

## Scale
- Minimum: **50,000 rows** for usable model
- Recommended: **200,000–500,000 rows** for robust cross-phase generalisation
- Each scenario = ~900 ticks × 14 nodes = ~12,600 rows

---

## Example Rows

```csv
current_crowd,capacity,crowd_pct,inflow_rate,outflow_rate,queue_length,avg_neighbor_density,minutes_since_phase_start,phase_pre,phase_entry_surge,phase_event,phase_interval,phase_exit_surge,phase_post,did_exceed_threshold,node_id,node_type,tick,scenario_id
2450,3000,0.817,145.2,62.8,0.0,0.623,8.3,0,1,0,0,0,0,1,GATE_B,gate,342,1
1820,3000,0.607,88.1,95.4,0.0,0.401,12.1,0,1,0,0,0,0,0,GATE_B,gate,180,1
4210,5000,0.842,287.6,198.3,142.8,0.714,4.5,0,0,0,1,0,0,1,CONCOURSE_E,concourse,2780,1
15200,18000,0.844,420.1,1680.5,0.0,0.810,3.1,0,0,0,0,1,0,0,STAND_LOWER,stand,4100,2
980,2000,0.490,120.3,88.7,0.0,0.382,2.8,0,1,0,0,0,0,0,JUNCTION_NE,junction,410,3
1820,2000,0.910,180.4,42.1,284.3,0.871,15.2,0,1,0,0,0,0,1,JUNCTION_NE,junction,756,4
```

---

## How to Use
1. Generate the dataset using this spec (use a generative model or simulation)
2. Save as `backend/data/external_training_data.csv`
3. Run: `python backend/train_model.py --external-data data/external_training_data.csv`
   (The `--external-data` flag, when present, merges external CSV with simulator-generated data)

Or to train entirely on external data:
```bash
python backend/train_model.py --external-data data/external_training_data.csv --runs 0
```
