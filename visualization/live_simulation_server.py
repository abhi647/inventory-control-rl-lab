import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from stable_baselines3 import PPO


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from inventory_control_environment.supply_chain_env import SupplyChainEnv


MODEL_PATH = REPO_ROOT / "trained_models" / "ppo_inventory_control_agent.zip"
HTML_PATH = ROOT / "live_simulation.html"


def manual_order_to_action(order_quantity: int, max_order_quantity: int) -> np.ndarray:
    bounded_order = max(0, min(order_quantity, max_order_quantity))
    scaled_action = (bounded_order * 2 / max_order_quantity) - 1
    return np.array([scaled_action], dtype=np.float32)


class SimulationSession:
    def __init__(self, model_path: Path, default_seed: int = 7, default_max_steps: int = 60):
        if not model_path.exists():
            raise FileNotFoundError(f"Expected trained model at {model_path}")

        self.model = PPO.load(str(model_path))
        self.default_seed = default_seed
        self.default_max_steps = default_max_steps
        self.env = None
        self.seed = default_seed
        self.max_steps = default_max_steps
        self.done = False
        self.current_observation = None
        self.cumulative_reward = 0.0
        self.history = []
        self.last_policy = "trained"
        self.reset(default_seed, default_max_steps)

    def reset(self, seed: int | None = None, max_steps: int | None = None) -> dict:
        if self.env is not None:
            self.env.close()

        self.seed = self.default_seed if seed is None else int(seed)
        self.max_steps = self.default_max_steps if max_steps is None else int(max_steps)
        self.env = SupplyChainEnv(max_steps=self.max_steps)
        self.current_observation, _ = self.env.reset(seed=self.seed)
        self.cumulative_reward = 0.0
        self.history = []
        self.done = False
        self.last_policy = "trained"
        return self.serialize_state()

    def choose_action(self, policy: str, manual_order: int | None) -> tuple[np.ndarray, int]:
        if policy == "trained":
            action, _ = self.model.predict(self.current_observation, deterministic=True)
            order_quantity = int(((float(action[0]) + 1) / 2) * self.env.max_order_quantity)
            return np.array(action, dtype=np.float32), order_quantity

        if policy == "baseline":
            order_quantity = 30
            return manual_order_to_action(order_quantity, self.env.max_order_quantity), order_quantity

        if policy == "manual":
            if manual_order is None:
                raise ValueError("manual_order is required when policy is 'manual'")
            order_quantity = int(manual_order)
            return manual_order_to_action(order_quantity, self.env.max_order_quantity), order_quantity

        raise ValueError(f"Unsupported policy: {policy}")

    def step(self, policy: str, manual_order: int | None = None) -> dict:
        if self.done:
            return self.serialize_state()

        action, requested_order = self.choose_action(policy, manual_order)
        observation, reward, terminated, truncated, info = self.env.step(action)

        self.current_observation = observation
        self.done = bool(terminated or truncated)
        self.last_policy = policy
        self.cumulative_reward += float(reward)

        history_entry = {
            "step": len(self.history) + 1,
            "policy": policy,
            "requested_order": requested_order,
            "executed_order": info["order_quantity"],
            "action_raw": round(float(action[0]), 4),
            "reward": round(float(reward), 2),
            "cumulative_reward": round(self.cumulative_reward, 2),
            "factory_inventory": round(info["factory_inventory"], 2),
            "warehouse_inventory": round(info["warehouse_inventory"], 2),
            "market_demand": info["market_demand"],
            "units_sold": info["units_sold"],
            "unmet_demand": info["unmet_demand"],
            "revenue": round(info["revenue"], 2),
            "holding_cost": round(info["holding_cost"], 2),
            "unmet_demand_penalty": round(info["unmet_demand_penalty"], 2),
            "invalid_action_penalty": round(info["invalid_action_penalty"], 2),
            "sim_time": round(info["sim_time"], 2),
        }
        self.history.append(history_entry)
        return self.serialize_state()

    def current_state(self) -> dict:
        observation = self.current_observation if self.current_observation is not None else np.zeros(3, dtype=np.float32)
        latest = self.history[-1] if self.history else None
        return {
            "seed": self.seed,
            "max_steps": self.max_steps,
            "done": self.done,
            "policy": self.last_policy,
            "step": len(self.history),
            "factory_inventory": round(float(observation[0]), 2),
            "warehouse_inventory": round(float(observation[1]), 2),
            "market_demand": round(float(observation[2]), 2),
            "cumulative_reward": round(self.cumulative_reward, 2),
            "latest_reward": None if latest is None else latest["reward"],
            "latest_revenue": None if latest is None else latest["revenue"],
            "latest_units_sold": None if latest is None else latest["units_sold"],
            "latest_unmet_demand": None if latest is None else latest["unmet_demand"],
        }

    def serialize_state(self) -> dict:
        total_sold_units = sum(item["units_sold"] for item in self.history)
        total_unmet_demand = sum(item["unmet_demand"] for item in self.history)
        total_demand = total_sold_units + total_unmet_demand
        fill_rate = (total_sold_units / total_demand * 100) if total_demand else 0.0

        return {
            "state": self.current_state(),
            "history": self.history,
            "summary": {
                "total_sold_units": total_sold_units,
                "total_unmet_demand": total_unmet_demand,
                "fill_rate": round(fill_rate, 2),
                "max_order_quantity": self.env.max_order_quantity,
            },
        }


class SimulationHandler(BaseHTTPRequestHandler):
    session: SimulationSession | None = None

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, body: str, content_type: str = "text/html; charset=utf-8", status: int = HTTPStatus.OK) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path in ("/", "/live_simulation.html"):
            self._send_text(HTML_PATH.read_text(encoding="utf-8"))
            return

        if parsed.path == "/api/state":
            self._send_json(self.session.serialize_state())
            return

        if parsed.path == "/health":
            self._send_json({"ok": True})
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        payload = self._read_json()

        try:
            if parsed.path == "/api/reset":
                state = self.session.reset(
                    seed=payload.get("seed"),
                    max_steps=payload.get("max_steps"),
                )
                self._send_json(state)
                return

            if parsed.path == "/api/step":
                state = self.session.step(
                    policy=payload.get("policy", "trained"),
                    manual_order=payload.get("manual_order"),
                )
                self._send_json(state)
                return

        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a live inventory-control simulation server.")
    parser.add_argument("--port", type=int, default=8780, help="Local HTTP port.")
    parser.add_argument("--seed", type=int, default=7, help="Default reset seed.")
    parser.add_argument("--steps", type=int, default=60, help="Default max steps per episode.")
    args = parser.parse_args()

    SimulationHandler.session = SimulationSession(
        model_path=MODEL_PATH,
        default_seed=args.seed,
        default_max_steps=args.steps,
    )

    server = ThreadingHTTPServer(("127.0.0.1", args.port), SimulationHandler)
    print(f"Serving live simulation on http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        SimulationHandler.session.env.close()
        server.server_close()


if __name__ == "__main__":
    main()
