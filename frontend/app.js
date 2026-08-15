/**
 * app.js — CrowdFlow AI Command Center Frontend Engine
 * =====================================================
 * Handles:
 *  1. WebSocket connection lifecycle + message dispatch
 *  2. Canvas venue map rendering (dynamic heatmaps, flow particles, reroute arrows)
 *  3. Chart.js congestion timeline (live, rolling 120-tick window)
 *  4. Counterfactual comparison modal + chart (enhanced with safety scores)
 *  5. Simulation controls (start/stop/reset)
 *  6. Cost-weight slider live-update
 *  7. AI Decision feed (enhanced with risk levels)
 *  8. Venue preset loader
 *  9. KPI Command Center metrics
 * 10. AI Operator Alert panel
 * 11. Explainability factor bars
 * 12. Predictive timeline table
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
let currentVenueId = 'stadium';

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

// Particle system
let particles = [];
const PARTICLE_MAX = 300;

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
      if (msg.type === 'init')            handleInit(msg);
      else if (msg.type === 'tick')       handleTick(msg);
      else if (msg.type === 'venue_changed') handleVenueChanged(msg);
      else if (msg.type === 'pong')       { /* heartbeat ok */ }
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

let _pingInterval = null;
function startPingLoop() {
  if (_pingInterval) clearInterval(_pingInterval);
  _pingInterval = setInterval(() => {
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
  currentVenueId = msg.venue_id || 'stadium';
  if (msg.model_ready) {
    document.getElementById('model-pill').style.display = 'flex';
  }
  // LLM status
  if (msg.llm_ready) {
    document.getElementById('llm-pill').style.display = 'flex';
    document.getElementById('llm-pill-label').textContent = `\uD83E\uDDE0 ${msg.llm_model || 'LLM Active'}`;
    document.getElementById('chat-status-tag').textContent = msg.llm_model || 'Groq';
    document.getElementById('briefing-model').textContent = msg.llm_model || '';
  }
  // Populate venue dropdown
  if (msg.available_venues) {
    populateVenueDropdown(msg.available_venues, currentVenueId);
  }
  // Update map title
  updateMapTitle();
  initTimelineChart();
  startRenderLoop();
}

function handleTick(msg) {
  lastSnapshot = msg;
  updateKPICards(msg);
  updatePhaseBadge(msg.phase);
  updateDecisionFeed(msg.recent_decisions || []);
  updateAlertFeed(msg.alerts || []);
  updateTimelineChart(msg);
  updateMapInfo(msg);
  updatePredictiveTimeline(msg.predicted_timelines || {});
  updateExplainability(msg.ai_decisions || [], msg.llm_analysis || null);
  updateStrategicBriefing(msg.llm_briefing, msg.llm_analysis);
}

function handleVenueChanged(msg) {
  venueData = msg.venue;
  currentVenueId = msg.venue_id || currentVenueId;
  lastSnapshot = null;
  trackedNodes = [];
  particles = [];

  // Reset timeline chart
  if (timelineChart) {
    timelineChart.data.labels = [];
    timelineChart.data.datasets = [];
    timelineChart.update();
  }

  updateMapTitle();
  // Update config sliders
  if (msg.config) {
    for (const k of ['alpha', 'beta', 'gamma']) {
      if (msg.config[k] !== undefined) {
        const slider = document.getElementById(`slider-${k}`);
        if (slider) {
          slider.value = msg.config[k];
          document.getElementById(`val-${k}`).textContent = msg.config[k].toFixed(2);
        }
      }
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Venue preset loader
// ─────────────────────────────────────────────────────────────────────────────
function populateVenueDropdown(venues, currentId) {
  const dd = document.getElementById('venue-dropdown');
  dd.innerHTML = '';
  for (const v of venues) {
    const opt = document.createElement('option');
    opt.value = v.id;
    opt.textContent = `${v.icon || '📍'} ${v.name}`;
    if (v.id === currentId) opt.selected = true;
    dd.appendChild(opt);
  }
}

async function loadVenue(venueId) {
  if (venueId === currentVenueId) return;
  try {
    const res = await fetch(`${API_BASE}/api/venue/load`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ venue_id: venueId }),
    });
    const data = await res.json();
    if (data.ok) {
      currentVenueId = venueId;
      // Reset UI
      document.getElementById('decision-feed').innerHTML = '<p class="empty-state">No rerouting decisions yet…</p>';
      document.getElementById('alert-feed').innerHTML = '<p class="empty-state">No active alerts</p>';
      document.getElementById('predict-table-wrap').innerHTML = '<p class="empty-state">Predictions will appear during simulation</p>';
      document.getElementById('btn-start').disabled = false;
      document.getElementById('btn-stop').disabled = true;
    }
  } catch (e) {
    console.error('Venue load failed:', e);
  }
}

function updateMapTitle() {
  const title = document.getElementById('map-title');
  if (venueData && venueData.venue) {
    title.textContent = `Venue Map — ${venueData.venue.name}`;
  }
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

  // Draw animated flow particles
  if (snap && snap.edges) {
    updateParticles(snap.edges, edgeMap, reroutes);
    drawParticles();
  }

  // Draw visual agents
  if (snap && snap.agents) drawAgents(snap.agents, nodeMap);

  // Draw dynamic heatmap nodes
  drawNodes(venueData.nodes, nodeMap, reroutes);

  // Draw reroute flow arrows
  if (snap && snap.active_reroutes && snap.active_reroutes.length > 0) {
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

// ── Flow Particles ────────────────────────────────────────────────────────────
function updateParticles(edgesData, edgeMap, reroutes) {
  const now = performance.now() / 1000;

  // Update existing particles
  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.progress += p.speed;
    if (p.progress >= 1.0) {
      particles.splice(i, 1);
    }
  }

  // Spawn new particles based on edge flow
  if (!venueData || !venueData.edges) return;

  for (const edge of venueData.edges) {
    const eState = edgeMap[edge.id] || {};
    const flow = eState.flow || 0;
    const capacity = edge.capacity || 100;
    const util = Math.min(flow / capacity, 1.0);

    // Particle spawn rate proportional to utilization
    const targetCount = Math.floor(util * 4);
    const currentCount = particles.filter(p => p.edgeId === edge.id).length;

    if (currentCount < targetCount && particles.length < PARTICLE_MAX && Math.random() < 0.3) {
      const srcDef = venueData.nodes.find(n => n.id === edge.source);
      const dstDef = venueData.nodes.find(n => n.id === edge.target);
      if (!srcDef || !dstDef) continue;

      const isReroute = reroutes.has(edge.id);
      particles.push({
        edgeId: edge.id,
        sx: srcDef.position.x * SCALE_X,
        sy: srcDef.position.y * SCALE_Y,
        dx: dstDef.position.x * SCALE_X,
        dy: dstDef.position.y * SCALE_Y,
        progress: 0,
        speed: 0.008 + util * 0.012,
        isReroute: isReroute,
        size: 2 + util * 2,
      });
    }
  }
}

function drawParticles() {
  for (const p of particles) {
    const t = p.progress;
    // Position along quadratic curve
    const mx = (p.sx + p.dx) / 2;
    const my = (p.sy + p.dy) / 2 - 18;
    const x = (1-t)*(1-t)*p.sx + 2*(1-t)*t*mx + t*t*p.dx;
    const y = (1-t)*(1-t)*p.sy + 2*(1-t)*t*my + t*t*p.dy;

    ctx.beginPath();
    ctx.arc(x, y, p.size, 0, Math.PI * 2);

    if (p.isReroute) {
      ctx.fillStyle = `rgba(56,189,248,${0.8 - t * 0.3})`;
      ctx.shadowColor = '#38bdf8';
      ctx.shadowBlur = 6;
    } else {
      ctx.fillStyle = `rgba(99,102,241,${0.6 - t * 0.3})`;
      ctx.shadowColor = 'transparent';
      ctx.shadowBlur = 0;
    }
    ctx.fill();
    ctx.shadowBlur = 0;

    // Trail
    if (t > 0.05) {
      const tt = t - 0.05;
      const tx = (1-tt)*(1-tt)*p.sx + 2*(1-tt)*tt*mx + tt*tt*p.dx;
      const ty = (1-tt)*(1-tt)*p.sy + 2*(1-tt)*tt*my + tt*tt*p.dy;
      ctx.beginPath();
      ctx.arc(tx, ty, p.size * 0.5, 0, Math.PI * 2);
      ctx.fillStyle = p.isReroute ? 'rgba(56,189,248,0.2)' : 'rgba(99,102,241,0.15)';
      ctx.fill();
    }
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

// ── Dynamic Heatmap Nodes ────────────────────────────────────────────────────
const NODE_RADII = { gate: 22, concourse: 28, junction: 16, stand: 32, vip: 16, exit: 18 };

function drawNodes(nodes, nodeMap, reroutes) {
  const now = Date.now() / 1000;

  for (const nodeDef of nodes) {
    const state    = nodeMap[nodeDef.id] || {};
    const severity = state.congestion_severity || 'green';
    const pct      = state.crowd_pct || 0;
    const x = nodeDef.position.x * SCALE_X;
    const y = nodeDef.position.y * SCALE_Y;
    const r = NODE_RADII[nodeDef.type] || 20;

    // ── Dynamic Heatmap: pulsing gradient based on severity ──
    const pulse = 0.5 + 0.5 * Math.sin(now * (severity === 'red' ? 5 : severity === 'yellow' ? 3 : 1.5));
    const heatRadius = r + 8 + (severity === 'red' ? 12 * pulse : severity === 'yellow' ? 6 * pulse : 2);

    // Outer heat glow
    let heatColor1, heatColor2;
    if (severity === 'red') {
      heatColor1 = `rgba(239,68,68,${0.3 + 0.25 * pulse})`;
      heatColor2 = `rgba(249,115,22,${0.08 + 0.07 * pulse})`;
    } else if (severity === 'yellow') {
      heatColor1 = `rgba(245,158,11,${0.25 + 0.15 * pulse})`;
      heatColor2 = `rgba(249,115,22,${0.05 + 0.03 * pulse})`;
    } else {
      heatColor1 = `rgba(99,102,241,${0.15 + 0.1 * pulse})`;
      heatColor2 = 'transparent';
    }

    ctx.beginPath();
    ctx.arc(x, y, heatRadius, 0, Math.PI * 2);
    const heatGrd = ctx.createRadialGradient(x, y, r * 0.3, x, y, heatRadius);
    heatGrd.addColorStop(0, heatColor1);
    heatGrd.addColorStop(0.6, heatColor2);
    heatGrd.addColorStop(1, 'transparent');
    ctx.fillStyle = heatGrd;
    ctx.fill();

    // Critical: additional expanding ring
    if (severity === 'red' && pct > 0.85) {
      const ringRadius = r + 4 + 20 * pulse;
      ctx.beginPath();
      ctx.arc(x, y, ringRadius, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(239,68,68,${0.4 * (1 - pulse)})`;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Outer ring (node body)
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

      // Dynamic fill gradient based on severity
      let fillColor;
      if (severity === 'red') {
        const grad = ctx.createRadialGradient(x, y, 0, x, y, r - 3);
        grad.addColorStop(0, `rgba(249,115,22,${0.4 + 0.2 * pulse})`);
        grad.addColorStop(1, `rgba(239,68,68,${0.5 + 0.2 * pulse})`);
        fillColor = grad;
      } else if (severity === 'yellow') {
        const grad = ctx.createRadialGradient(x, y, 0, x, y, r - 3);
        grad.addColorStop(0, `rgba(245,158,11,${0.3 + 0.1 * pulse})`);
        grad.addColorStop(1, `rgba(249,115,22,${0.4 + 0.1 * pulse})`);
        fillColor = grad;
      } else {
        fillColor = `rgba(99,102,241,${0.25 + 0.1 * pulse})`;
      }
      ctx.fillStyle = fillColor;
      ctx.fill();
    }

    // Border
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    const borderColor = severity === 'red'    ? '#ef4444' :
                        severity === 'yellow' ? '#f59e0b' :
                                               '#6366f1';
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = severity === 'red' ? 2.5 : 1.8;
    if (severity === 'red') {
      ctx.shadowColor = '#ef4444';
      ctx.shadowBlur = 8 * pulse;
    }
    ctx.stroke();
    ctx.shadowBlur = 0;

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
// KPI Command Center Cards
// ─────────────────────────────────────────────────────────────────────────────
function updateKPICards(msg) {
  const m = msg.metrics || {};
  const r = msg.risk_summary || {};

  // Active Crowd
  const totalCrowd = Math.round(m.total_entered || 0);
  document.getElementById('val-crowd').textContent = totalCrowd.toLocaleString();

  // Congested Zones
  const zones = msg.congested_zones || 0;
  const zonesEl = document.getElementById('val-zones');
  zonesEl.textContent = zones;
  const zonesCard = document.getElementById('kpi-zones');
  zonesCard.className = 'kpi-card' + (zones > 0 ? ' kpi-card--danger' : '');

  // AI Interventions
  document.getElementById('val-interventions').textContent = msg.intervention_count || 0;

  // Crowd Redirected
  const redirected = Math.round(msg.crowd_redirected || 0);
  document.getElementById('val-redirected').textContent = redirected.toLocaleString();

  // Safety Score
  const safety = msg.safety_score || 100;
  const safetyEl = document.getElementById('val-safety');
  safetyEl.textContent = safety.toFixed(0);
  const safetyCard = document.getElementById('kpi-safety');
  if (safety < 40) {
    safetyCard.className = 'kpi-card kpi-card--danger';
  } else if (safety < 70) {
    safetyCard.className = 'kpi-card';
    safetyEl.style.background = 'linear-gradient(135deg, #f59e0b, #f97316)';
    safetyEl.style.webkitBackgroundClip = 'text';
  } else {
    safetyCard.className = 'kpi-card kpi-card--safety';
    safetyEl.style.background = '';
  }

  // Lead-time banner (from decisions)
  const decisions = msg.recent_decisions || [];
  const rerouteDecision = decisions.find(d => d.action === 'reroute_applied');
  if (rerouteDecision && rerouteDecision.lead_time_s > 0) {
    // Decision feed handles this now
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// AI Operator Alert Panel
// ─────────────────────────────────────────────────────────────────────────────
function updateAlertFeed(alerts) {
  if (!alerts || alerts.length === 0) return;

  const feed = document.getElementById('alert-feed');

  // Clear empty state
  const empty = feed.querySelector('.empty-state');
  if (empty) empty.remove();

  for (const alert of alerts) {
    // De-dup by node_id (only keep latest per node)
    const existing = feed.querySelector(`[data-alert-node="${alert.node_id}"]`);
    if (existing) existing.remove();

    const banner = document.createElement('div');
    banner.className = `alert-banner alert-banner--${alert.severity}`;
    banner.dataset.alertNode = alert.node_id;

    const actionsHtml = (alert.actions || []).slice(0, 3).map(a =>
      `<span class="alert-action-tag">${a}</span>`
    ).join('');

    banner.innerHTML = `
      <div class="alert-banner__content">
        <div class="alert-banner__severity">${alert.severity} — ${alert.node_name || alert.node_id}</div>
        <div class="alert-banner__message">${alert.message}</div>
        <div class="alert-banner__actions">${actionsHtml}</div>
      </div>
      <div class="alert-banner__confidence">${(alert.confidence * 100).toFixed(0)}%</div>
    `;

    feed.insertBefore(banner, feed.firstChild);

    // Keep max 5 alerts
    while (feed.children.length > 5) {
      feed.removeChild(feed.lastChild);
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Predictive Timeline Table
// ─────────────────────────────────────────────────────────────────────────────
function updatePredictiveTimeline(timelines) {
  const wrap = document.getElementById('predict-table-wrap');

  // Get entries: { node_id: [{t_plus_s, predicted_pct, risk_level}, ...] }
  const entries = Object.entries(timelines);
  if (entries.length === 0) return;

  // Show top 3 highest-risk nodes
  const sorted = entries.sort((a, b) => {
    const maxA = Math.max(...a[1].map(t => t.predicted_pct));
    const maxB = Math.max(...b[1].map(t => t.predicted_pct));
    return maxB - maxA;
  }).slice(0, 3);

  let html = `<table class="predict-table">
    <thead><tr>
      <th>Node</th>
      <th>T+60s</th>
      <th>T+120s</th>
      <th>T+180s</th>
      <th>T+240s</th>
      <th>T+300s</th>
    </tr></thead><tbody>`;

  for (const [nodeId, timeline] of sorted) {
    const nodeName = nodeId.replace(/_/g, ' ');
    html += `<tr><td style="color:var(--text-primary);font-weight:600;font-family:var(--font-body)">${nodeName}</td>`;
    for (const pred of timeline) {
      const pctStr = (pred.predicted_pct * 100).toFixed(0) + '%';
      html += `<td class="predict-cell--${pred.risk_level}">
        ${pctStr}
        <span class="predict-risk-badge predict-risk-badge--${pred.risk_level}">${pred.risk_level}</span>
      </td>`;
    }
    html += '</tr>';
  }

  html += '</tbody></table>';
  wrap.innerHTML = html;
}

// ─────────────────────────────────────────────────────────────────────────────
// Explainability Panel (enhanced with LLM narratives)
// ─────────────────────────────────────────────────────────────────────────────
function updateExplainability(aiDecisions, llmAnalysis) {
  if (!aiDecisions || aiDecisions.length === 0) return;

  const container = document.getElementById('explain-factors');

  // Pick the highest-risk decision to explain
  const topDecision = aiDecisions.reduce((a, b) =>
    (a.predicted_risk || 0) > (b.predicted_risk || 0) ? a : b
  );

  if (!topDecision || !topDecision.contributing_factors) return;

  let html = '';

  // LLM narrative block (if available)
  if (llmAnalysis && llmAnalysis.strategic_assessment) {
    html += `<div class="llm-narrative">
      <p>${llmAnalysis.strategic_assessment}</p>`;

    if (llmAnalysis.recommended_priorities && llmAnalysis.recommended_priorities.length > 0) {
      html += '<ul class="llm-priorities">';
      for (const p of llmAnalysis.recommended_priorities) {
        html += `<li>${p}</li>`;
      }
      html += '</ul>';
    }
    html += '</div>';
  }

  html += `<div style="font-size:0.72rem;color:var(--text-secondary);margin-bottom:8px">
    <strong style="color:var(--text-primary)">${topDecision.node_name || topDecision.node_id}</strong>
    — ${topDecision.risk_level} risk (${(topDecision.confidence * 100).toFixed(0)}% confidence)
  </div>`;

  for (const f of topDecision.contributing_factors) {
    const barPct = Math.min(100, f.contribution * 100);
    html += `
      <div class="factor-row">
        <span class="factor-name">${f.factor}</span>
        <div class="factor-bar-wrap">
          <div class="factor-bar" style="width:${barPct}%"></div>
        </div>
        <span class="factor-pct">${(f.contribution * 100).toFixed(0)}%</span>
      </div>`;
  }

  container.innerHTML = html;
}

function toggleExplain() {
  const content = document.getElementById('explain-content');
  const icon = document.getElementById('explain-icon');
  if (content.style.display === 'none') {
    content.style.display = 'block';
    icon.classList.add('rotated');
  } else {
    content.style.display = 'none';
    icon.classList.remove('rotated');
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// AI Strategic Briefing
// ─────────────────────────────────────────────────────────────────────────────
function updateStrategicBriefing(briefing, llmAnalysis) {
  const panel = document.getElementById('briefing-panel');
  if (!briefing && !llmAnalysis) return;

  panel.style.display = 'block';

  // Briefing text
  if (briefing) {
    document.getElementById('briefing-content').innerHTML = `<p>${briefing}</p>`;
  }

  // Meta tags from LLM analysis
  if (llmAnalysis) {
    const meta = document.getElementById('briefing-meta');
    let metaHtml = '';

    if (llmAnalysis.overall_threat_level) {
      metaHtml += `<span class="briefing-tag briefing-tag--${llmAnalysis.overall_threat_level}">${llmAnalysis.overall_threat_level}</span>`;
    }
    if (llmAnalysis.confidence) {
      metaHtml += `<span class="briefing-tag" style="background:rgba(99,102,241,0.12);color:var(--accent-2)">${(llmAnalysis.confidence * 100).toFixed(0)}% confidence</span>`;
    }

    meta.innerHTML = metaHtml;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// AI Copilot Chat
// ─────────────────────────────────────────────────────────────────────────────
let _chatSending = false;

async function sendChat() {
  const input = document.getElementById('chat-input');
  const message = input.value.trim();
  if (!message || _chatSending) return;

  _chatSending = true;
  input.value = '';
  const sendBtn = document.getElementById('chat-send-btn');
  sendBtn.disabled = true;

  // Add user message
  appendChatMessage('user', message);

  // Show typing indicator
  const typingEl = showTypingIndicator();

  try {
    const res = await fetch(`${API_BASE}/api/ai/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    });
    const data = await res.json();

    // Remove typing indicator
    removeTypingIndicator(typingEl);

    if (data.response) {
      appendChatMessage('ai', data.response);
    } else {
      appendChatMessage('ai', 'Sorry, I couldn\'t generate a response. Please try again.');
    }
  } catch (e) {
    removeTypingIndicator(typingEl);
    appendChatMessage('ai', `Connection error: ${e.message}. Make sure the server is running.`);
  }

  _chatSending = false;
  sendBtn.disabled = false;
  input.focus();
}

function appendChatMessage(role, content) {
  const messages = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = `chat-message chat-message--${role}`;

  const avatar = role === 'ai' ? '\uD83E\uDDE0' : '\uD83D\uDC64';
  div.innerHTML = `
    <div class="chat-avatar">${avatar}</div>
    <div class="chat-bubble">${escapeHtml(content)}</div>
  `;

  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

function showTypingIndicator() {
  const messages = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = 'chat-message chat-message--ai';
  div.id = 'chat-typing-msg';
  div.innerHTML = `
    <div class="chat-avatar">\uD83E\uDDE0</div>
    <div class="chat-bubble">
      <div class="chat-typing">
        <div class="chat-typing-dot"></div>
        <div class="chat-typing-dot"></div>
        <div class="chat-typing-dot"></div>
      </div>
    </div>
  `;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
  return div;
}

function removeTypingIndicator(el) {
  if (el && el.parentNode) el.parentNode.removeChild(el);
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function toggleChat() {
  const container = document.getElementById('chat-container');
  const icon = document.getElementById('chat-icon');
  if (container.style.display === 'none') {
    container.style.display = 'flex';
    icon.classList.add('rotated');
  } else {
    container.style.display = 'none';
    icon.classList.remove('rotated');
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

  if (timelineChart) {
    timelineChart.destroy();
    timelineChart = null;
  }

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
      const { ctx: c, chartArea, scales: { y } } = chart;
      if (!chartArea) return;
      const { left, right } = chartArea;
      const yPx = y.getPixelForValue(0.85);
      c.save();
      c.strokeStyle = 'rgba(239,68,68,0.4)';
      c.lineWidth   = 1;
      c.setLineDash([4, 4]);
      c.beginPath();
      c.moveTo(left, yPx); c.lineTo(right, yPx);
      c.stroke();
      c.font = '9px Inter';
      c.fillStyle = 'rgba(239,68,68,0.7)';
      c.fillText('85% threshold', left + 4, yPx - 4);
      c.restore();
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

    let ds = timelineChart.data.datasets.find(d => d.label === nid.replace(/_/g, ' '));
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
// Decision Feed (Groq AI Intelligence Command Center)
// ─────────────────────────────────────────────────────────────────────────────
function updateDecisionFeed(decisions) {
  if (!decisions || decisions.length === 0) return;

  const feed = document.getElementById('decision-feed');

  for (const dec of decisions) {
    // Don't re-add if already shown (de-dup by tick+node)
    const key = `${dec.tick || Date.now()}-${dec.node_id}`;
    if (feed.querySelector(`[data-key="${key}"]`)) continue;

    const card = document.createElement('div');
    const isReroute = dec.action === 'reroute_applied' || dec.recommended_action === 'REROUTE';
    const isCancel  = dec.action === 'reroute_cancelled' || dec.recommended_action === 'MONITOR';
    
    card.className = `decision-card decision-card--${isReroute ? 'reroute' : isCancel ? 'cancel' : 'hold'}`;
    card.dataset.key = key;

    const riskLevel = dec.risk_level || (dec.predicted_risk > 0.8 ? 'CRITICAL' : dec.predicted_risk > 0.6 ? 'HIGH' : 'MEDIUM');
    const riskColor = riskLevel === 'CRITICAL' || riskLevel === 'HIGH' ? '#ef4444' :
                      riskLevel === 'MEDIUM' ? '#f59e0b' : '#10b981';

    const costInfo = dec.reroute_decision ? buildCostPills(dec.reroute_decision) : '';

    const staffingHtml = dec.staffing_recommendation ? 
      `<div style="font-size:0.68rem;color:var(--accent-2);margin-top:3px">👮 ${dec.staffing_recommendation}</div>` : '';
    const signageHtml  = dec.signage_recommendation ? 
      `<div style="font-size:0.68rem;color:var(--accent-3);margin-top:2px">🪧 ${dec.signage_recommendation}</div>` : '';
    const impactHtml   = dec.estimated_impact ? 
      `<div style="font-size:0.68rem;color:var(--green);margin-top:2px">📈 Impact: ${dec.estimated_impact}</div>` : '';
    const fallbackTag  = dec.fallback ? 
      `<span class="cost-pill" style="color:var(--yellow);border-color:var(--yellow)">Rule Fallback</span>` : 
      `<span class="cost-pill" style="color:var(--purple);border-color:var(--purple)">Groq AI</span>`;

    card.innerHTML = `
      <div class="decision-card__header">
        <span class="decision-card__action decision-card__action--${isReroute ? 'reroute' : isCancel ? 'cancel' : 'hold'}">
          ${dec.recommended_action || (isReroute ? '↗ Reroute' : isCancel ? '✓ Cleared' : '⏸ Hold')}
        </span>
        <span class="decision-card__risk" style="color:${riskColor}">
          ${riskLevel} (${dec.confidence || (dec.predicted_risk ? (dec.predicted_risk*100).toFixed(0) : 85)}% conf)
        </span>
        ${fallbackTag}
      </div>
      <div class="decision-card__reasoning">${dec.reasoning || dec.explanation?.operator_explanation || 'Operational decision active.'}</div>
      ${staffingHtml}
      ${signageHtml}
      ${impactHtml}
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
  particles = [];
  document.getElementById('btn-start').disabled = false;
  document.getElementById('btn-stop').disabled  = true;
  document.getElementById('decision-feed').innerHTML = '<p class="empty-state">No rerouting decisions yet…</p>';
  document.getElementById('alert-feed').innerHTML = '<p class="empty-state">No active alerts</p>';
  document.getElementById('predict-table-wrap').innerHTML = '<p class="empty-state">Predictions will appear during simulation</p>';
  lastSnapshot = null;

  // Reset KPIs
  document.getElementById('val-crowd').textContent = '–';
  document.getElementById('val-zones').textContent = '–';
  document.getElementById('val-interventions').textContent = '–';
  document.getElementById('val-redirected').textContent = '–';
  document.getElementById('val-safety').textContent = '–';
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
// Counterfactual modal (enhanced)
// ─────────────────────────────────────────────────────────────────────────────
async function runCounterfactual() {
  document.getElementById('cf-modal').style.display = 'flex';
  document.getElementById('cf-spinner').style.display = 'flex';
  document.getElementById('chart-cf').style.display   = 'none';
  document.getElementById('cf-summary').style.display = 'none';

  if (cfChart) { cfChart.destroy(); cfChart = null; }

  // Generate dynamic seed per analysis run
  const dynamicSeed = Math.floor(Math.random() * 900000) + 1000;

  try {
    const res = await fetch(`${API_BASE}/api/counterfactual`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ ticks: 600, seed: dynamicSeed }),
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

  // Enhanced: critical zones and safety score
  document.getElementById('cf-crit-without').textContent  = `${summary.critical_zones_without} zones`;
  document.getElementById('cf-crit-with').textContent     = `${summary.critical_zones_with} zones`;
  document.getElementById('cf-safety-delta').textContent  =
    `+${(summary.safety_score_with - summary.safety_score_without).toFixed(0)} pts`;

  // Chart
  const cfCanvas = document.getElementById('chart-cf');
  cfCanvas.style.display = 'block';
  document.getElementById('cf-spinner').style.display = 'none';

  // Downsample to ~150 points for clarity
  const step = Math.max(1, Math.floor(with_rerouting.length / 150));
  const labels    = with_rerouting.filter((_, i) => i % step === 0).map(t => t.tick);
  const withData  = with_rerouting.filter((_, i) => i % step === 0).map(t => t.peak_congestion);
  const woData    = without_rerouting.filter((_, i) => i % step === 0).map(t => t.peak_congestion);

  cfChart = new Chart(cfCanvas.getContext('2d'), {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label:           'Without AI Rerouting',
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
