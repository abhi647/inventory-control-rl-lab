import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build_dashboard import build_dashboard


PNG_PATH = ROOT / "academic_policy_comparison.png"
SVG_PATH = ROOT / "academic_policy_comparison.svg"
TRAINED_CSV_PATH = ROOT / "trained_trace.csv"
BASELINE_CSV_PATH = ROOT / "baseline_trace.csv"
SUMMARY_CSV_PATH = ROOT / "policy_summary.csv"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, dashboard_data: dict) -> None:
    summaries = []
    for policy_key in ("trained", "baseline"):
        summary = dashboard_data["traces"][policy_key]["summary"]
        summaries.append(
            {
                "policy": policy_key,
                "total_reward": summary["total_reward"],
                "total_sold_units": summary["total_sold_units"],
                "total_unmet_demand": summary["total_unmet_demand"],
                "fill_rate": summary["fill_rate"],
            }
        )

    write_csv(path, summaries)


def build_figure(dashboard_data: dict, png_path: Path, svg_path: Path) -> None:
    trained = dashboard_data["traces"]["trained"]
    baseline = dashboard_data["traces"]["baseline"]

    trained_steps = trained["steps"]
    baseline_steps = baseline["steps"]
    step_index = [step["step"] for step in trained_steps]
    demand = [step["market_demand"] for step in trained_steps]

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "black",
            "axes.linewidth": 0.8,
            "grid.color": "#d0d0d0",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "savefig.facecolor": "white",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    fig.suptitle(
        f"Inventory Control Policy Comparison\nSeed={dashboard_data['meta']['seed']}  Steps={dashboard_data['meta']['steps']}",
        fontsize=14,
        y=1.02,
    )

    trained_color = "#1f4e79"
    baseline_color = "#4d4d4d"
    demand_color = "#b3b3b3"

    def style_axis(ax):
        ax.grid(True, axis="both")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(1, step_index[-1])

    ax = axes[0, 0]
    ax.step(step_index, [step["order_quantity"] for step in trained_steps], where="post", color=trained_color, linewidth=1.8, label="Trained order")
    ax.step(step_index, [step["order_quantity"] for step in baseline_steps], where="post", color=baseline_color, linewidth=1.5, linestyle="--", label="Baseline order")
    ax.plot(step_index, demand, color=demand_color, linewidth=1.2, linestyle=":", label="Demand")
    ax.set_title("A. Ordering Policy vs Demand")
    ax.set_xlabel("Step")
    ax.set_ylabel("Units")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    style_axis(ax)

    ax = axes[0, 1]
    ax.step(step_index, [step["warehouse_inventory"] for step in trained_steps], where="post", color=trained_color, linewidth=1.8, label="Trained inventory")
    ax.step(step_index, [step["warehouse_inventory"] for step in baseline_steps], where="post", color=baseline_color, linewidth=1.5, linestyle="--", label="Baseline inventory")
    ax.set_title("B. Warehouse Inventory Buffer")
    ax.set_xlabel("Step")
    ax.set_ylabel("Units in warehouse")
    ax.legend(frameon=False, loc="upper right")
    style_axis(ax)

    ax = axes[1, 0]
    ax.step(step_index, [step["unmet_demand"] for step in trained_steps], where="post", color=trained_color, linewidth=1.8, label="Trained unmet demand")
    ax.step(step_index, [step["unmet_demand"] for step in baseline_steps], where="post", color=baseline_color, linewidth=1.5, linestyle="--", label="Baseline unmet demand")
    ax.set_title("C. Stockout Pressure")
    ax.set_xlabel("Step")
    ax.set_ylabel("Unmet demand (units)")
    ax.legend(frameon=False, loc="upper right")
    style_axis(ax)

    ax = axes[1, 1]
    ax.plot(step_index, [step["cumulative_reward"] for step in trained_steps], color=trained_color, linewidth=1.8, label="Trained cumulative reward")
    ax.plot(step_index, [step["cumulative_reward"] for step in baseline_steps], color=baseline_color, linewidth=1.5, linestyle="--", label="Baseline cumulative reward")
    ax.set_title("D. Cumulative Reward")
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.legend(frameon=False, loc="upper right")
    style_axis(ax)

    trained_summary = trained["summary"]
    baseline_summary = baseline["summary"]
    reward_delta = trained_summary["total_reward"] - baseline_summary["total_reward"]

    note = (
        "Summary: "
        f"trained reward={trained_summary['total_reward']:.1f}, "
        f"baseline reward={baseline_summary['total_reward']:.1f}, "
        f"delta={reward_delta:.1f}; "
        f"trained fill rate={trained_summary['fill_rate']:.1f}%, "
        f"baseline fill rate={baseline_summary['fill_rate']:.1f}%."
    )
    fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=9)

    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate raw academic-style inventory-control figures.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for demand generation.")
    parser.add_argument("--steps", type=int, default=40, help="Number of steps to plot.")
    args = parser.parse_args()

    dashboard_data = build_dashboard(seed=args.seed, steps=args.steps)

    write_csv(TRAINED_CSV_PATH, dashboard_data["traces"]["trained"]["steps"])
    write_csv(BASELINE_CSV_PATH, dashboard_data["traces"]["baseline"]["steps"])
    write_summary(SUMMARY_CSV_PATH, dashboard_data)
    build_figure(dashboard_data, PNG_PATH, SVG_PATH)

    print(f"Wrote {PNG_PATH}")
    print(f"Wrote {SVG_PATH}")
    print(f"Wrote {TRAINED_CSV_PATH}")
    print(f"Wrote {BASELINE_CSV_PATH}")
    print(f"Wrote {SUMMARY_CSV_PATH}")


if __name__ == "__main__":
    main()
