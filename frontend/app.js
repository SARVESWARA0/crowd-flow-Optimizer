/**
 * app.js — CrowdFlow AI Frontend Engine
 * ======================================
 * Handles:
 *  1. WebSocket connection lifecycle + message dispatch
 *  2. Canvas venue map rendering (nodes, edges, flow agents, reroute arrows)
 *  3. Chart.js congestion timeline (live, rolling 120-tick window)
 *  4. Counterfactual comparison modal + chart
 *  5. Simulation controls (start/stop/reset)
 *  6. Cost-weight slider live-update
 *  7. AI Decision feed
 */

'use strict';

// ─────────────────────────────────────────────────────────────────────────────
// Config
// ─────────────────────────────────────────────────────────────────────────────
const API_BASE    = 'http://localhost:8000';
const WS_URL      = 'ws://localhost:8000/ws/simulation';
const TIMELINE_WINDOW = 120;   // ticks shown in rolling timeline chart

// ─────────────────────────────────────────────────────────────────────────────
// State
// ─────────────────────────────────────────────────────────────────────────────
let ws           = null;
let venueData    = null;
let lastSnapshot = null;
let animFrameId  = null;
let cfChart      = null;
let timelineChart = null;

// Rolling timeline data
const timelineData = {
  labels:  [],
  datasets: {},   // node_id → float[]
};

// Track nodes to show in timeline (top 4 by peak)
let trackedNodes = [];
const NODE_COLORS = [
  '#6366f1', '#06b6d4', '#f59e0b', '#ef4444',
  '#10b981', '#a855f7', '#f97316', '#38bdf8',
];

// ─────────────────────────────────────────────────────────────────────────────
// Canvas setup
// ─────────────────────────────────────────────────────────────────────────────
const canvas   = document.getElementById('venue-canvas');
const ctx      = canvas.getContext('2d');

// Scale factor: map position coords → canvas pixels
const MAP_W    = 760;
const MAP_H    = 560;
const SCALE_X  = MAP_W / 780;  // venue_data positions designed at 780×560
const SCALE_Y  = MAP_H / 560;

// ─────────────────────────────────────────────────────────────────────────────
// WebSocket
// ─────────────────────────────────────────────────────────────────────────────
function connectWS() {
  updateWSStatus('connecting');
  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    updateWSStatus('connected');
    hideOverlay();
    startPingLoop();
  };

  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === 'init')       handleInit(msg);
      else if (msg.type === 'tick')  handleTick(msg);
      else if (msg.type === 'pong')  { /* heartbeat ok */ }
    } catch (e) {
      console.error('WS parse error:', e);
    }
  };

  ws.onerror = () => updateWSStatus('error');
  ws.onclose = () => {
    updateWSStatus('disconnected');
    setTimeout(connectWS, 2500);   // auto-reconnect
  };
}

function startPingLoop() {
  setInterval(() => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'ping' }));
    }
  }, 8000);
}

// ─────────────────────────────────────────────────────────────────────────────
// Message handlers
// ─────────────────────────────────────────────────────────────────────────────
function handleInit(msg) {
  venueData = msg.venue;
  if (msg.model_ready) {
    document.getElementById('model-pill').style.display = 'flex';
  }
  initTimelineChart();
  startRenderLoop();
}

function handleTick(msg) {
  lastSnapshot = msg;
  updateMetricsPanel(msg);
  updatePhaseBadge(msg.phase);
  updateDecisionFeed(msg.recent_decisions || []);
  updateTimelineChart(msg);
  updateMapInfo(msg);
}

// ─────────────────────────────────────────────────────────────────────────────
// Canvas rendering
// ─────────────────────────────────────────────────────────────────────────────
function startRenderLoop() {
  if (animFrameId) cancelAnimationFrame(animFrameId);
  function loop() {
    renderFrame();
    animFrameId = requestAnimationFrame(loop);
  }
  loop();
}

function renderFrame() {
  ctx.clearRect(0, 0, MAP_W, MAP_H);

  if (!venueData) return;

  const snap = lastSnapshot;
  const nodeMap  = snap ? buildNodeMap(snap.nodes)  : {};
  const edgeMap  = snap ? buildEdgeStateMap(snap.edges) : {};
  const reroutes = snap ? new Set(snap.active_reroutes.map(r => r.alt_edge_id)) : new Set();

  // Draw subtle grid
  drawGrid();

  // Draw edges first (below nodes)
  drawEdges(venueData.edges, nodeMap, edgeMap, reroutes);

  // Draw visual agents
  if (snap && snap.agents) drawAgents(snap.agents, nodeMap);

  // Draw nodes on top
  drawNodes(venueData.nodes, nodeMap, reroutes);

  // Draw reroute flow arrows
  if (snap && snap.active_reroutes.length > 0) {
    drawRerouteArrows(snap.active_reroutes, nodeMap);
  }
}

function buildNodeMap(nodes) {
  const m = {};
  for (const n of nodes) m[n.id] = n;
  return m;
}

function buildEdgeStateMap(edges) {
  const m = {};
  for (const e of edges) m[e.id] = e;
  return m;
}

// ── Grid ────────────────────────────────────────────────────────────────────
function drawGrid() {
  ctx.strokeStyle = 'rgba(99,102,241,0.04)';
  ctx.lineWidth   = 1;
  const step = 40;
  for (let x = 0; x < MAP_W; x += step) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, MAP_H); ctx.stroke();
  }
  for (let y = 0; y < MAP_H; y += step) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(MAP_W, y); ctx.stroke();
  }
}

// ── Edges ────────────────────────────────────────────────────────────────────
function drawEdges(edges, nodeMap, edgeMap, reroutes) {
  for (const edge of edges) {
    const srcDef  = venueData.nodes.find(n => n.id === edge.source);
    const dstDef  = venueData.nodes.find(n => n.id === edge.target);
    if (!srcDef || !dstDef) continue;

    const sx = srcDef.position.x * SCALE_X;
    const sy = srcDef.position.y * SCALE_Y;
    const dx = dstDef.position.x * SCALE_X;
    const dy = dstDef.position.y * SCALE_Y;

    const eState = edgeMap[edge.id] || {};
    const util   = eState.utilization || 0;
    const isReroute = reroutes.has(edge.id);

    // Line width by utilization
    const lw = 1.5 + util * 5;

    ctx.beginPath();
    ctx.moveTo(sx, sy);

    // Slight curve for visual clarity
    const mx = (sx + dx) / 2;
    const my = (sy + dy) / 2 - 18;
    ctx.quadraticCurveTo(mx, my, dx, dy);

    if (isReroute) {
      ctx.strokeStyle = `rgba(56,189,248,${0.6 + util * 0.4})`;
      ctx.lineWidth   = lw + 1.5;
      ctx.setLineDash([8, 4]);
      ctx.shadowColor  = '#38bdf8';
      ctx.shadowBlur   = 10;
    } else if (util > 0.7) {
      ctx.strokeStyle = `rgba(239,68,68,${0.3 + util * 0.5})`;
      ctx.lineWidth   = lw;
      ctx.setLineDash([]);
      ctx.shadowColor  = '#ef4444';
      ctx.shadowBlur   = 8;
    } else {
      ctx.strokeStyle = `rgba(99,102,241,${0.15 + util * 0.4})`;
      ctx.lineWidth   = lw;
      ctx.setLineDash([]);
      ctx.shadowColor  = 'transparent';
      ctx.shadowBlur   = 0;
    }

    ctx.stroke();
    ctx.setLineDash([]);
    ctx.shadowBlur = 0;
  }
}

// ── Agents (crowd dots) ──────────────────────────────────────────────────────
function drawAgents(agents, nodeMap) {
  for (const agent of agents) {
    const nodeState = nodeMap[agent.node_id];
    const severity  = nodeState ? nodeState.congestion_severity : 'green';

    let color;
    if (severity === 'red')    color = 'rgba(239,68,68,0.7)';
    else if (severity === 'yellow') color = 'rgba(245,158,11,0.7)';
    else                       color = 'rgba(99,102,241,0.55)';

    ctx.beginPath();
    ctx.arc(agent.x * SCALE_X, agent.y * SCALE_Y, 2.5, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }
}

// ── Nodes ────────────────────────────────────────────────────────────────────
const NODE_RADII = { gate: 22, concourse: 28, junction: 16, stand: 32, vip: 16, exit: 18 };

function drawNodes(nodes, nodeMap, reroutes) {
  for (const nodeDef of nodes) {
    const state    = nodeMap[nodeDef.id] || {};
    const severity = state.congestion_severity || 'green';
    const pct      = state.crowd_pct || 0;
    const x = nodeDef.position.x * SCALE_X;
    const y = nodeDef.position.y * SCALE_Y;
    const r = NODE_RADII[nodeDef.type] || 20;

    // Glow
    const glowColor = severity === 'red'    ? 'rgba(239,68,68,0.45)'  :
                      severity === 'yellow' ? 'rgba(245,158,11,0.35)' :
                                             'rgba(99,102,241,0.25)';
    ctx.beginPath();
    ctx.arc(x, y, r + 8, 0, Math.PI * 2);
    const grd = ctx.createRadialGradient(x, y, r * 0.5, x, y, r + 8);
    grd.addColorStop(0, glowColor);
    grd.addColorStop(1, 'transparent');
    ctx.fillStyle = grd;
    ctx.fill();

    // Outer ring
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(10,14,26,0.92)';
    ctx.fill();

    // Congestion fill arc
    if (pct > 0) {
      ctx.beginPath();
      ctx.moveTo(x, y);
      const startAngle = -Math.PI / 2;
      const endAngle   = startAngle + Math.PI * 2 * pct;
      ctx.arc(x, y, r - 3, startAngle, endAngle);
      ctx.closePath();
      const fillColor = severity === 'red'    ? 'rgba(239,68,68,0.55)'  :
                        severity === 'yellow' ? 'rgba(245,158,11,0.45)' :
                                               'rgba(99,102,241,0.35)';
      ctx.fillStyle = fillColor;
      ctx.fill();
    }

    // Border
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.strokeStyle = severity === 'red'    ? '#ef4444' :
                      severity === 'yellow' ? '#f59e0b' :
                                             '#6366f1';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Node type icon
    const icon = nodeTypeIcon(nodeDef.type);
    ctx.font      = `${r > 20 ? 14 : 10}px Inter`;
    ctx.fillStyle = '#fff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(icon, x, y);

    // Percentage label
    if (pct > 0.01) {
      ctx.font      = 'bold 9px JetBrains Mono, monospace';
      ctx.fillStyle = severity === 'red'    ? '#fca5a5' :
                      severity === 'yellow' ? '#fde68a' :
                                             '#a5b4fc';
      ctx.fillText(`${(pct * 100).toFixed(0)}%`, x, y + r + 11);
    }

    // Node name label
    ctx.font      = '9px Inter';
    ctx.fillStyle = 'rgba(148,163,184,0.85)';
    ctx.fillText(nodeDef.name.split('—')[0].trim(), x, y - r - 8);
  }
}

function nodeTypeIcon(type) {
  return { gate: '🚪', concourse: '🏟', junction: '⊕', stand: '💺', vip: '⭐', exit: '🚪' }[type] || '●';
}

// ── Reroute arrows ────────────────────────────────────────────────────────────
function drawRerouteArrows(reroutes, nodeMap) {
  for (const rr of reroutes) {
    const altEdgeId = rr.alt_edge_id;
    const altEdge   = venueData.edges.find(e => e.id === altEdgeId);
    if (!altEdge) continue;

    const srcDef = venueData.nodes.find(n => n.id === altEdge.source);
    const dstDef = venueData.nodes.find(n => n.id === altEdge.target);
    if (!srcDef || !dstDef) continue;

    const sx = srcDef.position.x * SCALE_X;
    const sy = srcDef.position.y * SCALE_Y;
    const dx = dstDef.position.x * SCALE_X;
    const dy = dstDef.position.y * SCALE_Y;

    // Animated pulse arrow
    const now = Date.now() / 1000;
    const pulse = 0.5 + 0.5 * Math.sin(now * 3);

    ctx.save();
    ctx.strokeStyle = `rgba(56,189,248,${0.7 + 0.3 * pulse})`;
    ctx.lineWidth   = 3;
    ctx.shadowColor = '#38bdf8';
    ctx.shadowBlur  = 12 * pulse;
    ctx.setLineDash([10, 5]);

    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(dx, dy);
    ctx.stroke();

    // Arrowhead
    const angle  = Math.atan2(dy - sy, dx - sx);
    const aLen   = 12;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(dx, dy);
    ctx.lineTo(dx - aLen * Math.cos(angle - 0.4), dy - aLen * Math.sin(angle - 0.4));
    ctx.lineTo(dx - aLen * Math.cos(angle + 0.4), dy - aLen * Math.sin(angle + 0.4));
    ctx.closePath();
    ctx.fillStyle = `rgba(56,189,248,${0.8 + 0.2 * pulse})`;
    ctx.fill();
    ctx.restore();

    // "REROUTED" label
    const mx = (sx + dx) / 2;
    const my = (sy + dy) / 2;
    ctx.save();
    ctx.font      = 'bold 9px Inter';
    ctx.fillStyle = '#38bdf8';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = '#38bdf8';
    ctx.shadowBlur  = 8;
    ctx.fillText('REROUTED', mx, my - 12);
    ctx.restore();
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Metrics panel update
// ─────────────────────────────────────────────────────────────────────────────
function updateMetricsPanel(msg) {
  const m = msg.metrics || {};
  const r = msg.risk_summary || {};

  // Peak congestion
  const peak = m.peak_congestion_pct || 0;
  const peakEl = document.getElementById('val-peak');
  peakEl.textContent = `${(peak * 100).toFixed(1)}%`;
  peakEl.className = 'metric-card__value ' +
    (peak > 0.85 ? 'metric-card__value--danger' :
     peak > 0.60 ? 'metric-card__value--warning' : '');

  // ML risk
  const maxRisk = r.max_risk || 0;
  const riskEl  = document.getElementById('val-risk');
  riskEl.textContent = `${(maxRisk * 100).toFixed(1)}%`;
  riskEl.className = 'metric-card__value ' +
    (maxRisk > 0.80 ? 'metric-card__value--danger' :
     maxRisk > 0.55 ? 'metric-card__value--warning' : '');

  document.getElementById('val-wait').textContent =
    `${(m.avg_wait_time_s || 0).toFixed(1)}s`;
  document.getElementById('val-reroutes').textContent =
    m.active_reroute_count || 0;

  // Lead-time banner
  const decisions = msg.recent_decisions || [];
  const rerouteDecision = decisions.find(d => d.action === 'reroute_applied');
  if (rerouteDecision && rerouteDecision.lead_time_s > 0) {
    const banner = document.getElementById('lead-time-banner');
    banner.style.display = 'flex';
    document.getElementById('lead-time-text').textContent =
      `Intervened ${rerouteDecision.lead_time_s.toFixed(0)}s before bottleneck`;
    document.getElementById('lead-time-node').textContent =
      `at node: ${rerouteDecision.node_id}`;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Phase badge
// ─────────────────────────────────────────────────────────────────────────────
const PHASE_LABELS = {
  pre:         '🌅 Pre-Event',
  entry_surge: '🔴 Entry Surge',
  event:       '🎯 Live Event',
  interval:    '⏸ Interval',
  exit_surge:  '🔴 Exit Surge',
  post:        '🌙 Post-Event',
};

function updatePhaseBadge(phase) {
  document.getElementById('phase-badge').textContent = PHASE_LABELS[phase] || phase;
}

// ─────────────────────────────────────────────────────────────────────────────
// Map info bar
// ─────────────────────────────────────────────────────────────────────────────
function updateMapInfo(msg) {
  document.getElementById('info-tick').textContent     = msg.tick;
  document.getElementById('info-simtime').textContent  = formatSimTime(msg.sim_time_s);
  document.getElementById('info-arrivals').textContent = (msg.arrival_rate || 0).toFixed(1);
  document.getElementById('info-total').textContent    =
    Math.round(msg.metrics?.total_entered || 0).toLocaleString();
}

function formatSimTime(s) {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  return `${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}:${String(sec).padStart(2,'0')}`;
}

// ─────────────────────────────────────────────────────────────────────────────
// Timeline Chart
// ─────────────────────────────────────────────────────────────────────────────
function initTimelineChart() {
  const chartCanvas = document.getElementById('chart-timeline');
  const chartCtx    = chartCanvas.getContext('2d');

  timelineChart = new Chart(chartCtx, {
    type: 'line',
    data: { labels: [], datasets: [] },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation:  { duration: 0 },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          labels: {
            color: '#94a3b8',
            font: { family: 'Inter', size: 10 },
            boxWidth: 12,
          },
        },
        tooltip: {
          backgroundColor: 'rgba(10,14,26,0.95)',
          borderColor: 'rgba(99,102,241,0.3)',
          borderWidth: 1,
          titleColor: '#f1f5f9',
          bodyColor: '#94a3b8',
          titleFont: { family: 'JetBrains Mono', size: 11 },
          callbacks: {
            label: ctx => ` ${ctx.dataset.label}: ${(ctx.raw * 100).toFixed(1)}%`,
          },
        },
      },
      scales: {
        x: {
          ticks: { color: '#475569', font: { size: 9, family: 'JetBrains Mono' }, maxTicksLimit: 8 },
          grid:  { color: 'rgba(99,102,241,0.06)' },
        },
        y: {
          min: 0, max: 1,
          ticks: {
            color: '#475569',
            font: { size: 9, family: 'JetBrains Mono' },
            callback: v => `${(v * 100).toFixed(0)}%`,
          },
          grid: { color: 'rgba(99,102,241,0.06)' },
        },
      },
    },
  });

  // Danger threshold line plugin
  Chart.register({
    id: 'dangerLine',
    afterDraw(chart) {
      const { ctx, chartArea: { left, right }, scales: { y } } = chart;
      const yPx = y.getPixelForValue(0.85);
      ctx.save();
      ctx.strokeStyle = 'rgba(239,68,68,0.4)';
      ctx.lineWidth   = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(left, yPx); ctx.lineTo(right, yPx);
      ctx.stroke();
      ctx.font = '9px Inter';
      ctx.fillStyle = 'rgba(239,68,68,0.7)';
      ctx.fillText('85% threshold', left + 4, yPx - 4);
      ctx.restore();
    },
  });
}

function updateTimelineChart(msg) {
  if (!timelineChart || !msg.nodes) return;

  // Select top 4 highest-traffic nodes to track
  if (trackedNodes.length === 0 && msg.nodes.length > 0) {
    const sorted = [...msg.nodes].sort((a, b) => b.crowd_pct - a.crowd_pct);
    trackedNodes = sorted.slice(0, 4).map(n => n.id);
  }

  const label = msg.tick;
  timelineChart.data.labels.push(label);
  if (timelineChart.data.labels.length > TIMELINE_WINDOW) {
    timelineChart.data.labels.shift();
  }

  for (let i = 0; i < trackedNodes.length; i++) {
    const nid   = trackedNodes[i];
    const node  = msg.nodes.find(n => n.id === nid);
    const value = node ? node.crowd_pct : 0;

    let ds = timelineChart.data.datasets.find(d => d.label === nid);
    if (!ds) {
      const color = NODE_COLORS[i % NODE_COLORS.length];
      ds = {
        label:           nid.replace(/_/g, ' '),
        data:            [],
        borderColor:     color,
        backgroundColor: color.replace(')', ',0.08)').replace('rgb', 'rgba'),
        borderWidth:     2,
        pointRadius:     0,
        tension:         0.4,
        fill:            false,
      };
      timelineChart.data.datasets.push(ds);
    }
    ds.data.push(value);
    if (ds.data.length > TIMELINE_WINDOW) ds.data.shift();
  }

  timelineChart.update('none');
}

// ─────────────────────────────────────────────────────────────────────────────
// Decision Feed
// ─────────────────────────────────────────────────────────────────────────────
function updateDecisionFeed(decisions) {
  if (!decisions || decisions.length === 0) return;

  const feed = document.getElementById('decision-feed');

  for (const dec of decisions) {
    // Don't re-add if already shown (de-dup by tick+node)
    const key = `${dec.tick}-${dec.node_id}`;
    if (feed.querySelector(`[data-key="${key}"]`)) continue;

    const card = document.createElement('div');
    card.className = `decision-card decision-card--${dec.action === 'reroute_applied' ? 'reroute' : dec.action === 'reroute_cancelled' ? 'cancel' : 'hold'}`;
    card.dataset.key = key;

    const riskColor = dec.predicted_risk > 0.8  ? '#ef4444' :
                      dec.predicted_risk > 0.55 ? '#f59e0b' : '#10b981';

    const costInfo = dec.reroute_decision ? buildCostPills(dec.reroute_decision) : '';

    card.innerHTML = `
      <div class="decision-card__header">
        <span class="decision-card__action decision-card__action--${dec.action === 'reroute_applied' ? 'reroute' : dec.action === 'reroute_cancelled' ? 'cancel' : 'hold'}">
          ${dec.action === 'reroute_applied' ? '↗ Rerouted' :
            dec.action === 'reroute_cancelled' ? '✓ Cleared' : '⏸ Hold'}
        </span>
        <span class="decision-card__risk" style="color:${riskColor}">
          Risk: ${(dec.predicted_risk * 100).toFixed(0)}%
        </span>
        <span class="decision-card__tick">t=${dec.tick}</span>
      </div>
      <div class="decision-card__reasoning">${dec.reasoning}</div>
      ${costInfo}
    `;

    feed.insertBefore(card, feed.firstChild);

    // Remove empty-state placeholder
    const empty = feed.querySelector('.empty-state');
    if (empty) empty.remove();

    // Keep feed capped at 12 items
    while (feed.children.length > 12) {
      feed.removeChild(feed.lastChild);
    }
  }
}

function buildCostPills(reroute) {
  const alt = reroute.alternate_route;
  const cur = reroute.current_route;
  if (!alt || !cur) return '';

  return `
    <div class="decision-card__costs">
      <span class="cost-pill">Current: ${cur.total_cost?.toFixed(3)}</span>
      <span class="cost-pill" style="color:#38bdf8">Alt: ${alt.total_cost?.toFixed(3)}</span>
      <span class="cost-pill" style="color:#10b981">Save: ${(reroute.cost_saving_pct * 100).toFixed(1)}%</span>
    </div>
  `;
}

// ─────────────────────────────────────────────────────────────────────────────
// Simulation controls
// ─────────────────────────────────────────────────────────────────────────────
async function startSim() {
  await fetch(`${API_BASE}/api/simulate/start`, { method: 'POST' });
  document.getElementById('btn-start').disabled = true;
  document.getElementById('btn-stop').disabled  = false;
}

async function stopSim() {
  await fetch(`${API_BASE}/api/simulate/stop`, { method: 'POST' });
  document.getElementById('btn-start').disabled = false;
  document.getElementById('btn-stop').disabled  = true;
}

async function resetSim() {
  await fetch(`${API_BASE}/api/simulate/reset`, { method: 'POST' });
  // Clear timeline
  if (timelineChart) {
    timelineChart.data.labels   = [];
    timelineChart.data.datasets = [];
    timelineChart.update();
  }
  trackedNodes = [];
  document.getElementById('btn-start').disabled = false;
  document.getElementById('btn-stop').disabled  = true;
  document.getElementById('decision-feed').innerHTML = '<p class="empty-state">No rerouting decisions yet…</p>';
  document.getElementById('lead-time-banner').style.display = 'none';
  lastSnapshot = null;
}

// ─────────────────────────────────────────────────────────────────────────────
// Cost-weight sliders
// ─────────────────────────────────────────────────────────────────────────────
let sliderDebounce = null;
function updateWeight(param, value) {
  const v = parseFloat(value);
  document.getElementById(`val-${param}`).textContent = v.toFixed(2);
  document.getElementById(`eq-${param}`).textContent  = `${param === 'alpha' ? 'α' : param === 'beta' ? 'β' : 'γ'}(${v.toFixed(2)})`;

  clearTimeout(sliderDebounce);
  sliderDebounce = setTimeout(async () => {
    const body = {};
    body[param] = v;
    await fetch(`${API_BASE}/api/config`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(body),
    });
  }, 300);
}

// ─────────────────────────────────────────────────────────────────────────────
// Counterfactual modal
// ─────────────────────────────────────────────────────────────────────────────
async function runCounterfactual() {
  document.getElementById('cf-modal').style.display = 'flex';
  document.getElementById('cf-spinner').style.display = 'flex';
  document.getElementById('chart-cf').style.display   = 'none';
  document.getElementById('cf-summary').style.display = 'none';

  if (cfChart) { cfChart.destroy(); cfChart = null; }

  try {
    const res = await fetch(`${API_BASE}/api/counterfactual`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ ticks: 600, seed: 42 }),
    });
    const data = await res.json();
    renderCounterfactual(data);
  } catch (e) {
    console.error('Counterfactual failed:', e);
    document.getElementById('cf-spinner').innerHTML =
      '<p style="color:#ef4444">⚠ Failed to run counterfactual. Is the server running?</p>';
  }
}

function renderCounterfactual(data) {
  const { summary, with_rerouting, without_rerouting } = data;

  // Summary cards
  document.getElementById('cf-summary').style.display = 'grid';
  document.getElementById('cf-peak-without').textContent  = `${(summary.peak_without_rerouting * 100).toFixed(1)}%`;
  document.getElementById('cf-peak-with').textContent     = `${(summary.peak_with_rerouting * 100).toFixed(1)}%`;
  document.getElementById('cf-reduction').textContent     = `↓ ${(summary.peak_congestion_reduction_pct * 100).toFixed(1)}%`;
  document.getElementById('cf-wait-without').textContent  = `${summary.wait_without_rerouting_s.toFixed(1)}s`;
  document.getElementById('cf-wait-with').textContent     = `${summary.wait_with_rerouting_s.toFixed(1)}s`;
  document.getElementById('cf-wait-reduction').textContent = `↓ ${summary.wait_time_reduction_s.toFixed(1)}s`;

  // Chart
  const cfCanvas = document.getElementById('chart-cf');
  cfCanvas.style.display = 'block';
  document.getElementById('cf-spinner').style.display = 'none';

  // Downsample to ~150 points for clarity
  const step = Math.max(1, Math.floor(with_rerouting.length / 150));
  const labels    = with_rerouting.filter((_, i) => i % step === 0).map(t => t.tick);
  const withData  = with_rerouting.filter((_, i) => i % step === 0).map(t => t.peak_congestion);
  const woData    = without_rerouting.filter((_, i) => i % step === 0).map(t => t.peak_congestion);

  // Phase bands
  const phaseColors = {
    pre: 'rgba(99,102,241,0.04)', entry_surge: 'rgba(239,68,68,0.08)',
    event: 'rgba(16,185,129,0.05)', interval: 'rgba(245,158,11,0.07)',
    exit_surge: 'rgba(239,68,68,0.08)', post: 'rgba(99,102,241,0.04)',
  };

  cfChart = new Chart(cfCanvas.getContext('2d'), {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label:           'Without Rerouting',
          data:            woData,
          borderColor:     '#ef4444',
          backgroundColor: 'rgba(239,68,68,0.08)',
          borderWidth:     2.5,
          pointRadius:     0,
          tension:         0.35,
          fill:            true,
        },
        {
          label:           'With AI Rerouting',
          data:            withData,
          borderColor:     '#10b981',
          backgroundColor: 'rgba(16,185,129,0.08)',
          borderWidth:     2.5,
          pointRadius:     0,
          tension:         0.35,
          fill:            true,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 600 },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          labels: {
            color: '#94a3b8',
            font: { family: 'Inter', size: 12 },
            boxWidth: 16,
          },
        },
        tooltip: {
          backgroundColor: 'rgba(10,14,26,0.95)',
          borderColor:     'rgba(99,102,241,0.3)',
          borderWidth: 1,
          titleColor: '#f1f5f9',
          bodyColor:  '#94a3b8',
          callbacks: {
            label: ctx => ` ${ctx.dataset.label}: ${(ctx.raw * 100).toFixed(1)}%`,
          },
        },
      },
      scales: {
        x: {
          ticks: { color: '#475569', font: { size: 10, family: 'JetBrains Mono' }, maxTicksLimit: 10 },
          grid:  { color: 'rgba(99,102,241,0.06)' },
          title: { display: true, text: 'Simulation Tick', color: '#475569', font: { size: 11 } },
        },
        y: {
          min: 0, max: 1,
          ticks: {
            color: '#475569',
            font: { size: 10, family: 'JetBrains Mono' },
            callback: v => `${(v * 100).toFixed(0)}%`,
          },
          grid:  { color: 'rgba(99,102,241,0.06)' },
          title: { display: true, text: 'Peak Congestion', color: '#475569', font: { size: 11 } },
        },
      },
    },
  });
}

function closeCF() {
  document.getElementById('cf-modal').style.display = 'none';
}

// Close modal on backdrop click
document.getElementById('cf-modal').addEventListener('click', (e) => {
  if (e.target === document.getElementById('cf-modal')) closeCF();
});

// ─────────────────────────────────────────────────────────────────────────────
// Status helpers
// ─────────────────────────────────────────────────────────────────────────────
function updateWSStatus(state) {
  const dot   = document.getElementById('ws-dot');
  const label = document.getElementById('ws-label');

  dot.className = 'status-dot';
  if (state === 'connected') {
    dot.classList.add('status-dot--connected');
    label.textContent = 'Live';
  } else if (state === 'error' || state === 'disconnected') {
    dot.classList.add('status-dot--error');
    label.textContent = 'Disconnected';
  } else {
    label.textContent = 'Connecting…';
  }
}

function hideOverlay() {
  const overlay = document.getElementById('canvas-overlay');
  overlay.classList.add('hidden');
  setTimeout(() => { overlay.style.display = 'none'; }, 500);
}

// ─────────────────────────────────────────────────────────────────────────────
// Boot
// ─────────────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  connectWS();
  // Keyboard shortcuts
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeCF();
  });
});
