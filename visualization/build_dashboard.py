import argparse
import json
from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from inventory_control_environment.supply_chain_env import SupplyChainEnv


MODEL_PATH = ROOT.parent / "trained_models" / "ppo_inventory_control_agent.zip"
TRACE_PATH = ROOT / "simulation_trace.json"
HTML_PATH = ROOT / "simulation_dashboard.html"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Inventory Control Simulation Replay</title>
  <style>
    :root {
      --bg: #f5efe5;
      --panel: rgba(255, 251, 245, 0.88);
      --ink: #1d2a33;
      --muted: #596770;
      --accent: #b7410e;
      --accent-soft: #f0c7b2;
      --teal: #1f6f78;
      --teal-soft: #b8dde1;
      --gold: #d8a03d;
      --line: rgba(29, 42, 51, 0.12);
      --shadow: 0 18px 48px rgba(61, 39, 19, 0.12);
      --radius: 20px;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      font-family: "Avenir Next", "Trebuchet MS", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(216, 160, 61, 0.22), transparent 28%),
        radial-gradient(circle at top right, rgba(31, 111, 120, 0.18), transparent 25%),
        linear-gradient(180deg, #fcf6ee 0%, var(--bg) 100%);
    }

    .shell {
      width: min(1220px, calc(100vw - 32px));
      margin: 28px auto 36px;
    }

    .hero {
      padding: 28px 30px;
      border-radius: calc(var(--radius) + 4px);
      background:
        linear-gradient(135deg, rgba(29, 42, 51, 0.94), rgba(31, 111, 120, 0.9)),
        linear-gradient(90deg, rgba(255, 255, 255, 0.08), transparent);
      color: #f9f6f1;
      box-shadow: var(--shadow);
      position: relative;
      overflow: hidden;
    }

    .hero::after {
      content: "";
      position: absolute;
      inset: auto -8% -32% auto;
      width: 340px;
      height: 340px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(216, 160, 61, 0.42), rgba(216, 160, 61, 0));
      pointer-events: none;
    }

    .eyebrow {
      text-transform: uppercase;
      letter-spacing: 0.14em;
      font-size: 12px;
      color: rgba(249, 246, 241, 0.74);
      margin-bottom: 8px;
    }

    h1 {
      font-family: "Iowan Old Style", "Georgia", serif;
      font-size: clamp(32px, 5vw, 50px);
      line-height: 1.02;
      margin: 0 0 12px;
      max-width: 720px;
    }

    .hero p {
      margin: 0;
      max-width: 760px;
      color: rgba(249, 246, 241, 0.82);
      font-size: 16px;
    }

    .grid {
      display: grid;
      gap: 18px;
      margin-top: 18px;
    }

    .summary-grid {
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }

    .comparison-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
      align-items: start;
    }

    .charts-grid {
      grid-template-columns: 1.35fr 1fr;
    }

    .panel {
      background: var(--panel);
      border: 1px solid rgba(255, 255, 255, 0.6);
      backdrop-filter: blur(14px);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
    }

    .metric {
      padding: 18px 20px;
    }

    .metric-label {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .metric-value {
      margin-top: 6px;
      font-size: 28px;
      font-weight: 700;
    }

    .metric-note {
      margin-top: 8px;
      color: var(--muted);
      font-size: 13px;
    }

    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 20px 22px;
    }

    .controls-left {
      display: flex;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }

    .button {
      border: none;
      border-radius: 999px;
      padding: 10px 16px;
      background: var(--ink);
      color: #fff;
      font-weight: 600;
      cursor: pointer;
    }

    .button.secondary {
      background: rgba(29, 42, 51, 0.08);
      color: var(--ink);
    }

    input[type="range"] {
      width: min(460px, 100%);
      accent-color: var(--accent);
    }

    .step-readout {
      font-size: 14px;
      color: var(--muted);
    }

    .track {
      position: relative;
      padding: 18px 20px 22px;
    }

    .track-header {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }

    .track-title {
      font-size: 24px;
      font-weight: 700;
    }

    .track-badge {
      padding: 7px 11px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }

    .badge-trained {
      background: rgba(31, 111, 120, 0.12);
      color: var(--teal);
    }

    .badge-baseline {
      background: rgba(183, 65, 14, 0.12);
      color: var(--accent);
    }

    .track-subtitle {
      color: var(--muted);
      font-size: 14px;
      margin-bottom: 16px;
    }

    .flow {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      align-items: stretch;
      margin-bottom: 16px;
    }

    .node {
      padding: 16px;
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.72);
      border: 1px solid rgba(29, 42, 51, 0.08);
      position: relative;
      overflow: hidden;
    }

    .node::before {
      content: "";
      position: absolute;
      inset: 0;
      background: linear-gradient(135deg, rgba(255, 255, 255, 0.45), transparent 60%);
      pointer-events: none;
    }

    .node-label {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.09em;
      color: var(--muted);
    }

    .node-value {
      font-size: 34px;
      font-weight: 700;
      margin-top: 8px;
      line-height: 1;
    }

    .node-meta {
      margin-top: 10px;
      color: var(--muted);
      font-size: 14px;
    }

    .bar {
      margin-top: 14px;
      height: 10px;
      border-radius: 999px;
      background: rgba(29, 42, 51, 0.08);
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      border-radius: inherit;
      background: linear-gradient(90deg, var(--gold), var(--accent));
    }

    .bar-fill.teal {
      background: linear-gradient(90deg, #4aa7ad, var(--teal));
    }

    .step-metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }

    .mini {
      padding: 14px 14px 12px;
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.76);
      border: 1px solid rgba(29, 42, 51, 0.06);
    }

    .mini-label {
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
    }

    .mini-value {
      font-size: 22px;
      font-weight: 700;
    }

    .chart-panel {
      padding: 18px 20px 20px;
    }

    .chart-title {
      font-size: 20px;
      font-weight: 700;
      margin-bottom: 10px;
    }

    .chart-note {
      color: var(--muted);
      font-size: 14px;
      margin-bottom: 16px;
    }

    svg {
      width: 100%;
      height: auto;
      display: block;
    }

    .legend {
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      margin-top: 12px;
      color: var(--muted);
      font-size: 13px;
    }

    .legend-swatch {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      display: inline-block;
      margin-right: 6px;
    }

    .narrative {
      padding: 18px 20px 20px;
      font-size: 15px;
      color: var(--ink);
      line-height: 1.55;
    }

    .narrative strong {
      color: var(--accent);
    }

    @media (max-width: 980px) {
      .summary-grid,
      .comparison-grid,
      .charts-grid,
      .flow,
      .step-metrics {
        grid-template-columns: 1fr;
      }

      .controls {
        align-items: flex-start;
      }

      .node-value {
        font-size: 28px;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <section class="hero">
      <div class="eyebrow">Inventory Control Replay</div>
      <h1>See the supply chain move like a real operations story.</h1>
      <p>
        This replay compares the trained PPO policy against a fixed “always order 30 units” baseline.
        Move step by step through the same demand sequence and watch inventory, sales pressure, and
        reward evolve across the factory, warehouse, and market.
      </p>
    </section>

    <section class="grid summary-grid" id="summary-grid"></section>

    <section class="panel controls">
      <div class="controls-left">
        <button class="button" id="play-button">Play</button>
        <button class="button secondary" id="reset-button">Reset</button>
        <input type="range" id="step-slider" min="1" max="1" value="1" />
      </div>
      <div class="step-readout" id="step-readout"></div>
    </section>

    <section class="grid comparison-grid">
      <div class="panel track" id="trained-panel"></div>
      <div class="panel track" id="baseline-panel"></div>
    </section>

    <section class="grid charts-grid">
      <div class="panel chart-panel">
        <div class="chart-title">Cumulative Reward</div>
        <div class="chart-note">Higher is better. This is the running tradeoff between sales, holding cost, and unmet demand.</div>
        <div id="reward-chart"></div>
        <div class="legend">
          <span><span class="legend-swatch" style="background: #1f6f78"></span>Trained PPO</span>
          <span><span class="legend-swatch" style="background: #b7410e"></span>Baseline 30</span>
        </div>
      </div>
      <div class="panel chart-panel">
        <div class="chart-title">Warehouse Inventory</div>
        <div class="chart-note">This is the stock buffer that protects customer demand. Too low means stockouts. Too high means idle inventory.</div>
        <div id="inventory-chart"></div>
        <div class="legend">
          <span><span class="legend-swatch" style="background: #1f6f78"></span>Trained PPO</span>
          <span><span class="legend-swatch" style="background: #b7410e"></span>Baseline 30</span>
        </div>
      </div>
    </section>

    <section class="panel narrative" id="narrative"></section>
  </div>

  <script>
    const DASHBOARD_DATA = __DATA__;

    const slider = document.getElementById("step-slider");
    const playButton = document.getElementById("play-button");
    const resetButton = document.getElementById("reset-button");
    const stepReadout = document.getElementById("step-readout");
    const summaryGrid = document.getElementById("summary-grid");
    const trainedPanel = document.getElementById("trained-panel");
    const baselinePanel = document.getElementById("baseline-panel");
    const rewardChart = document.getElementById("reward-chart");
    const inventoryChart = document.getElementById("inventory-chart");
    const narrative = document.getElementById("narrative");

    const traces = DASHBOARD_DATA.traces;
    const maxSteps = Math.max(...Object.values(traces).map((trace) => trace.steps.length));
    slider.max = String(maxSteps);
    slider.value = "1";

    let currentStep = 1;
    let timer = null;

    function clampStep(trace, stepNumber) {
      return trace.steps[Math.min(stepNumber - 1, trace.steps.length - 1)];
    }

    function formatNumber(value) {
      return Number(value).toLocaleString(undefined, { maximumFractionDigits: 1 });
    }

    function formatSigned(value) {
      const number = Number(value);
      return `${number >= 0 ? "+" : ""}${number.toLocaleString(undefined, { maximumFractionDigits: 1 })}`;
    }

    function percent(value, total) {
      return Math.max(0, Math.min(100, (value / total) * 100));
    }

    function summaryMetric(label, value, note) {
      return `
        <div class="panel metric">
          <div class="metric-label">${label}</div>
          <div class="metric-value">${value}</div>
          <div class="metric-note">${note}</div>
        </div>
      `;
    }

    function renderSummary() {
      const trained = traces.trained.summary;
      const baseline = traces.baseline.summary;
      const rewardDelta = trained.total_reward - baseline.total_reward;
      const fillDelta = trained.fill_rate - baseline.fill_rate;
      const stockoutDelta = baseline.total_unmet_demand - trained.total_unmet_demand;

      summaryGrid.innerHTML = [
        summaryMetric(
          "Scenario",
          `${DASHBOARD_DATA.meta.steps} steps`,
          `Same demand seed (${DASHBOARD_DATA.meta.seed}) for both policies`
        ),
        summaryMetric(
          "Reward Advantage",
          formatSigned(rewardDelta),
          `Trained PPO ${rewardDelta >= 0 ? "beats" : "trails"} the baseline in total reward`
        ),
        summaryMetric(
          "Fill Rate Lift",
          `${formatSigned(fillDelta)}%`,
          `Customer demand fulfilled: ${trained.fill_rate.toFixed(1)}% vs ${baseline.fill_rate.toFixed(1)}%`
        ),
        summaryMetric(
          "Demand Saved",
          `${formatNumber(stockoutDelta)} units`,
          `How much unmet demand the trained policy avoids`
        ),
      ].join("");
    }

    function renderTrack(container, trace, stepNumber, labelClass, labelText) {
      const step = clampStep(trace, stepNumber);
      const factoryPct = percent(step.factory_inventory, trace.summary.factory_capacity);
      const warehousePct = percent(step.warehouse_inventory, trace.summary.warehouse_capacity);

      container.innerHTML = `
        <div class="track-header">
          <div class="track-title">${trace.label}</div>
          <div class="track-badge ${labelClass}">${labelText}</div>
        </div>
        <div class="track-subtitle">Step ${step.step} of ${trace.steps.length}. ${trace.description}</div>
        <div class="flow">
          <div class="node">
            <div class="node-label">Factory</div>
            <div class="node-value">${formatNumber(step.factory_inventory)}</div>
            <div class="node-meta">On-hand supply after this decision</div>
            <div class="bar"><div class="bar-fill" style="width: ${factoryPct}%"></div></div>
          </div>
          <div class="node">
            <div class="node-label">Warehouse</div>
            <div class="node-value">${formatNumber(step.warehouse_inventory)}</div>
            <div class="node-meta">Inventory buffer serving customer orders</div>
            <div class="bar"><div class="bar-fill teal" style="width: ${warehousePct}%"></div></div>
          </div>
          <div class="node">
            <div class="node-label">Market</div>
            <div class="node-value">${formatNumber(step.market_demand)}</div>
            <div class="node-meta">Demand signal for this simulated day</div>
            <div class="bar"><div class="bar-fill" style="width: ${percent(step.market_demand, 40)}%"></div></div>
          </div>
        </div>
        <div class="step-metrics">
          <div class="mini">
            <div class="mini-label">Order Placed</div>
            <div class="mini-value">${formatNumber(step.order_quantity)}</div>
          </div>
          <div class="mini">
            <div class="mini-label">Units Sold</div>
            <div class="mini-value">${formatNumber(step.units_sold)}</div>
          </div>
          <div class="mini">
            <div class="mini-label">Unmet Demand</div>
            <div class="mini-value">${formatNumber(step.unmet_demand)}</div>
          </div>
          <div class="mini">
            <div class="mini-label">Step Reward</div>
            <div class="mini-value">${formatSigned(step.reward)}</div>
          </div>
        </div>
        <div class="step-metrics" style="margin-top: 12px;">
          <div class="mini">
            <div class="mini-label">Cumulative Reward</div>
            <div class="mini-value">${formatSigned(step.cumulative_reward)}</div>
          </div>
          <div class="mini">
            <div class="mini-label">Revenue</div>
            <div class="mini-value">${formatSigned(step.revenue)}</div>
          </div>
          <div class="mini">
            <div class="mini-label">Holding Cost</div>
            <div class="mini-value">${formatSigned(-step.holding_cost)}</div>
          </div>
          <div class="mini">
            <div class="mini-label">Stockout Penalty</div>
            <div class="mini-value">${formatSigned(-(step.unmet_demand_penalty + step.invalid_action_penalty))}</div>
          </div>
        </div>
      `;
    }

    function createLineChart(seriesDefinitions, currentStepNumber) {
      const width = 700;
      const height = 280;
      const padding = 24;
      const allValues = seriesDefinitions.flatMap((series) => series.values);
      const minValue = Math.min(...allValues);
      const maxValue = Math.max(...allValues);
      const valueSpan = maxValue - minValue || 1;
      const stepSpan = maxSteps - 1 || 1;

      function point(stepIndex, value) {
        const x = padding + (stepIndex / stepSpan) * (width - padding * 2);
        const y = height - padding - ((value - minValue) / valueSpan) * (height - padding * 2);
        return `${x},${y}`;
      }

      const lines = seriesDefinitions.map((series) => {
        const points = series.values.map((value, index) => point(index, value)).join(" ");
        return `<polyline fill="none" stroke="${series.color}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round" points="${points}" />`;
      }).join("");

      const markers = seriesDefinitions.map((series) => {
        const idx = Math.min(currentStepNumber - 1, series.values.length - 1);
        const marker = point(idx, series.values[idx]).split(",");
        return `<circle cx="${marker[0]}" cy="${marker[1]}" r="5.5" fill="${series.color}" stroke="#fff7f1" stroke-width="3" />`;
      }).join("");

      const currentX = padding + ((currentStepNumber - 1) / stepSpan) * (width - padding * 2);
      const zeroY = height - padding - ((0 - minValue) / valueSpan) * (height - padding * 2);

      return `
        <svg viewBox="0 0 ${width} ${height}" aria-hidden="true">
          <rect x="0" y="0" width="${width}" height="${height}" rx="18" fill="rgba(255,255,255,0.55)"></rect>
          <line x1="${padding}" y1="${padding}" x2="${padding}" y2="${height - padding}" stroke="rgba(29,42,51,0.12)" />
          <line x1="${padding}" y1="${height - padding}" x2="${width - padding}" y2="${height - padding}" stroke="rgba(29,42,51,0.12)" />
          <line x1="${padding}" y1="${zeroY}" x2="${width - padding}" y2="${zeroY}" stroke="rgba(29,42,51,0.08)" stroke-dasharray="5 5" />
          <line x1="${currentX}" y1="${padding}" x2="${currentX}" y2="${height - padding}" stroke="rgba(29,42,51,0.18)" stroke-dasharray="6 8" />
          ${lines}
          ${markers}
        </svg>
      `;
    }

    function renderCharts(stepNumber) {
      rewardChart.innerHTML = createLineChart([
        { values: traces.trained.steps.map((step) => step.cumulative_reward), color: "#1f6f78" },
        { values: traces.baseline.steps.map((step) => step.cumulative_reward), color: "#b7410e" },
      ], stepNumber);

      inventoryChart.innerHTML = createLineChart([
        { values: traces.trained.steps.map((step) => step.warehouse_inventory), color: "#1f6f78" },
        { values: traces.baseline.steps.map((step) => step.warehouse_inventory), color: "#b7410e" },
      ], stepNumber);
    }

    function renderNarrative(stepNumber) {
      const trainedStep = clampStep(traces.trained, stepNumber);
      const baselineStep = clampStep(traces.baseline, stepNumber);
      const betterPolicy = trainedStep.reward >= baselineStep.reward ? "trained PPO" : "baseline";
      const demandGap = trainedStep.unmet_demand - baselineStep.unmet_demand;

      narrative.innerHTML = `
        At <strong>step ${stepNumber}</strong>, the trained policy orders <strong>${trainedStep.order_quantity}</strong> units while the
        baseline orders a fixed <strong>${baselineStep.order_quantity}</strong>. That produces a step reward of
        <strong>${formatSigned(trainedStep.reward)}</strong> for PPO versus <strong>${formatSigned(baselineStep.reward)}</strong> for the baseline.
        The key operational signal here is unmet demand: PPO leaves <strong>${trainedStep.unmet_demand}</strong> units unmet and the baseline leaves
        <strong>${baselineStep.unmet_demand}</strong>. In plain business terms, <strong>${betterPolicy}</strong> is handling the inventory tradeoff better
        at this moment, and the gap in missed demand is <strong>${Math.abs(demandGap)}</strong> units.
      `;
    }

    function render(stepNumber) {
      currentStep = stepNumber;
      slider.value = String(stepNumber);
      stepReadout.textContent = `Step ${stepNumber} / ${maxSteps} • Seed ${DASHBOARD_DATA.meta.seed}`;
      renderTrack(trainedPanel, traces.trained, stepNumber, "badge-trained", "Trained PPO");
      renderTrack(baselinePanel, traces.baseline, stepNumber, "badge-baseline", "Baseline 30");
      renderCharts(stepNumber);
      renderNarrative(stepNumber);
    }

    function togglePlayback() {
      if (timer) {
        clearInterval(timer);
        timer = null;
        playButton.textContent = "Play";
        return;
      }

      playButton.textContent = "Pause";
      timer = setInterval(() => {
        if (currentStep >= maxSteps) {
          togglePlayback();
          return;
        }
        render(currentStep + 1);
      }, 900);
    }

    playButton.addEventListener("click", togglePlayback);
    resetButton.addEventListener("click", () => {
      if (timer) {
        togglePlayback();
      }
      render(1);
    });
    slider.addEventListener("input", (event) => {
      if (timer) {
        togglePlayback();
      }
      render(Number(event.target.value));
    });

    renderSummary();
    render(1);
  </script>
</body>
</html>
"""


def order_to_action(order_quantity: int, max_order_quantity: int) -> np.ndarray:
    scaled_action = (order_quantity * 2 / max_order_quantity) - 1
    return np.array([scaled_action], dtype=np.float32)


def run_trace(label: str, description: str, seed: int, max_steps: int, model: PPO | None = None) -> dict:
    env = SupplyChainEnv(max_steps=max_steps)
    observation, _ = env.reset(seed=seed)
    cumulative_reward = 0.0
    total_sold_units = 0
    total_unmet_demand = 0
    steps = []

    for step_number in range(1, max_steps + 1):
        if model is None:
            action = order_to_action(30, env.max_order_quantity)
        else:
            action, _ = model.predict(observation, deterministic=True)

        observation, reward, terminated, truncated, info = env.step(action)
        cumulative_reward += float(reward)
        total_sold_units += info["units_sold"]
        total_unmet_demand += info["unmet_demand"]

        steps.append(
            {
                "step": step_number,
                "sim_time": round(info["sim_time"], 2),
                "action_raw": round(float(action[0]), 4),
                "order_quantity": info["order_quantity"],
                "factory_inventory": round(info["factory_inventory"], 2),
                "warehouse_inventory": round(info["warehouse_inventory"], 2),
                "market_demand": info["market_demand"],
                "units_sold": info["units_sold"],
                "unmet_demand": info["unmet_demand"],
                "revenue": round(info["revenue"], 2),
                "holding_cost": round(info["holding_cost"], 2),
                "unmet_demand_penalty": round(info["unmet_demand_penalty"], 2),
                "invalid_action_penalty": round(info["invalid_action_penalty"], 2),
                "reward": round(float(reward), 2),
                "cumulative_reward": round(cumulative_reward, 2),
            }
        )

        if terminated or truncated:
            break

    env.close()

    total_demand = total_sold_units + total_unmet_demand
    fill_rate = (total_sold_units / total_demand * 100) if total_demand else 0.0

    return {
        "label": label,
        "description": description,
        "steps": steps,
        "summary": {
            "total_reward": round(cumulative_reward, 2),
            "total_sold_units": total_sold_units,
            "total_unmet_demand": total_unmet_demand,
            "fill_rate": round(fill_rate, 1),
            "factory_capacity": 1000,
            "warehouse_capacity": 5000,
        },
    }


def build_dashboard(seed: int, steps: int) -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Expected trained model at {MODEL_PATH}")

    model = PPO.load(str(MODEL_PATH))

    dashboard_data = {
        "meta": {
            "seed": seed,
            "steps": steps,
            "model_path": str(MODEL_PATH),
        },
        "traces": {
            "trained": run_trace(
                label="Trained Policy",
                description="Learns a state-aware replenishment policy from repeated episodes.",
                seed=seed,
                max_steps=steps,
                model=model,
            ),
            "baseline": run_trace(
                label="Fixed Baseline",
                description="Always orders 30 units, regardless of warehouse pressure or demand swings.",
                seed=seed,
                max_steps=steps,
                model=None,
            ),
        },
    }

    return dashboard_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a self-contained inventory-control simulation dashboard.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for demand generation.")
    parser.add_argument("--steps", type=int, default=40, help="Number of simulation steps to render.")
    args = parser.parse_args()

    dashboard_data = build_dashboard(seed=args.seed, steps=args.steps)

    ROOT.mkdir(parents=True, exist_ok=True)
    TRACE_PATH.write_text(json.dumps(dashboard_data, indent=2), encoding="utf-8")
    HTML_PATH.write_text(
        HTML_TEMPLATE.replace("__DATA__", json.dumps(dashboard_data)),
        encoding="utf-8",
    )

    print(f"Wrote trace data to {TRACE_PATH}")
    print(f"Wrote dashboard HTML to {HTML_PATH}")


if __name__ == "__main__":
    main()
