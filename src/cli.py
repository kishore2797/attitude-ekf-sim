"""CLI convergence demo for the 6-state spacecraft attitude MEKF simulator."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .mekf import SimulationResult, run_simulation
from .nees import OutageWindow, format_nees_report, run_monte_carlo_nees


def format_convergence_markdown(result: SimulationResult) -> str:
    """Format MEKF simulation milestones as a crisp Markdown convergence table."""
    lines = [
        "## Spacecraft Attitude MEKF Convergence Summary",
        "",
        f"- **Duration:** {result.duration_s:.1f} s (`dt = {result.dt_s:.2f} s`)",
        f"- **Initial Attitude Error:** {result.initial_error_deg:.3f} deg",
        f"- **Final Attitude Error:** {result.final_error_deg:.4f} deg "
        f"(Steady-State RMS: {result.steady_state_rms_deg:.4f} deg)",
        f"- **True Gyro Bias (rad/s):** `{result.true_bias_rad_s}`",
        f"- **Estimated Gyro Bias (rad/s):** `{result.final_estimated_bias_rad_s}` "
        f"(||err|| = {result.final_bias_error_norm_rad_s:.6f} rad/s)",
        "",
        "| Time (s) | Attitude Error (deg) | 3-Sigma Bound (deg) | Gyro Bias Error (rad/s) |",
        "| ---: | ---: | ---: | ---: |",
    ]

    # Select representative checkpoints including t=0 and final sample
    target_times = {0.0, 1.0, 3.0, 5.0, 10.0, 20.0, 40.0, result.duration_s}
    for s in result.samples:
        if any(abs(s.t_s - t) < 1e-6 for t in target_times):
            lines.append(
                f"| {s.t_s:.1f} | {s.attitude_error_deg:.4f} | "
                f"{s.sigma_3_att_deg:.4f} | {s.bias_error_norm_rad_s:.6f} |"
            )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic spacecraft quaternion MEKF attitude simulation."
    )
    parser.add_argument(
        "--mode",
        choices=("convergence", "nees", "outage"),
        default="convergence",
    )
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--dt-s", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--q-scale", type=float, default=1.0)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--outage-start", type=float, default=20.0)
    parser.add_argument("--outage-end", type=float, default=35.0)
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        dest="output_format",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "convergence":
        result = run_simulation(
            duration_s=args.duration_s,
            dt_s=args.dt_s,
            seed=args.seed,
        )
        rendered = (
            result.to_json(indent=2)
            if args.output_format == "json"
            else format_convergence_markdown(result)
        )
    else:
        outages = (
            (OutageWindow(args.outage_start, args.outage_end),)
            if args.mode == "outage"
            else ()
        )
        report = run_monte_carlo_nees(
            num_runs=args.runs,
            duration_s=args.duration_s,
            dt_s=args.dt_s,
            base_seed=args.seed,
            q_scale=args.q_scale,
            confidence=args.confidence,
            outages=outages,
        )
        rendered = (
            report.to_json(indent=2)
            if args.output_format == "json"
            else format_nees_report(report)
        )
    print(rendered)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
