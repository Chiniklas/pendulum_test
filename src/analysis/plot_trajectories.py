"""Plot joint measurements and XZ paths for one double-pendulum simulation."""

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

from matplotlib.figure import Figure
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pendulum_control.model import DRIVEN_JOINTS, build_model


def simulate(model, initial_deg, torques, duration):
    data = mujoco.MjData(model)
    data.qpos[:] = np.deg2rad(initial_deg)
    data.ctrl[:] = torques
    joint_ids = model.actuator_trnid[:, 0]
    tip_id = model.site("tip_center").id
    count = math.ceil(duration / model.opt.timestep) + 1
    times = np.empty(count)
    # Rows are samples. Columns follow the model's actuator order.
    signals = np.empty((count, model.nu, 3))
    paths = np.empty((count, model.nu + 1, 2))
    for sample in range(count):
        mujoco.mj_forward(model, data)
        times[sample] = data.time
        signals[sample, :, 0] = data.qpos[model.jnt_qposadr[joint_ids]]
        signals[sample, :, 1] = data.qvel[model.jnt_dofadr[joint_ids]]
        signals[sample, :, 2] = data.qfrc_actuator[model.jnt_dofadr[joint_ids]]
        paths[sample, :-1] = data.xanchor[joint_ids][:, [0, 2]]
        paths[sample, -1] = data.site_xpos[tip_id, [0, 2]]
        if sample + 1 < count:
            mujoco.mj_step(model, data)
    return times, signals, paths


def plot_trajectories(model, times, signals, paths):
    fig = Figure(figsize=(11, 6), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=(1.3, 1))
    axes = [fig.add_subplot(grid[row, 0]) for row in range(3)]
    spatial = fig.add_subplot(grid[:, 1])
    colors = {"shoulder": "#bd4829", "elbow": "#13778b", "tip": "#936623"}
    labels = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    for i, label in enumerate(labels):
        for k, ax in enumerate(axes):
            ax.plot(times, signals[:, i, k], color=colors[label], label=label)
    for ax, unit in zip(axes, ("Angle (rad)", "Velocity (rad/s)", "Motor torque (N·m)")):
        ax.set_ylabel(unit)
        ax.grid(alpha=0.2)
    axes[0].set_title("Motor measurements")
    axes[0].legend()
    axes[-1].set_xlabel("Time (s)")
    for i, label in enumerate([*labels, "tip"]):
        x, z = paths[:, i].T
        spatial.plot(x, z, color=colors[label], linewidth=1.5, label=label)
        spatial.scatter(x[0], z[0], s=30, color=colors[label], zorder=3)
    spatial.set(xlabel="X (m)", ylabel="Z (m)", title="Paths in the swing plane")
    spatial.set_aspect("equal", adjustable="datalim")
    spatial.grid(alpha=0.2)
    spatial.legend()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=DRIVEN_JOINTS, default="fully_actuated")
    parser.add_argument("--duration", type=float, default=8, help="simulation time in seconds")
    parser.add_argument("--initial-deg", type=float, nargs=2, metavar=("SHOULDER", "ELBOW"),
                        default=(30, -15), help="initial joint angles in degrees")
    parser.add_argument("--torques", nargs="+", type=float,
                        help="constant torque in N·m per active motor, shoulder before elbow")
    parser.add_argument("--output", type=Path, help="output PNG path")
    args = parser.parse_args()
    model = build_model(args.mode)
    torques = args.torques if args.torques is not None else [0.] * model.nu
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    if len(torques) != model.nu:
        parser.error(f"{args.mode} needs {model.nu} torque value(s)")
    if not np.isfinite([*args.initial_deg, *torques]).all():
        parser.error("angles and torques must be finite")
    if np.any(torques < model.actuator_ctrlrange[:, 0]) or np.any(torques > model.actuator_ctrlrange[:, 1]):
        parser.error("torques must be within the model's motor limits")
    times, signals, paths = simulate(model, args.initial_deg, torques, args.duration)
    fig = plot_trajectories(model, times, signals, paths)
    fig.suptitle(f"Double pendulum  /  {args.mode}")
    output = args.output
    if output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = ROOT / "results" / stamp / "trajectories.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, format="png")
    print(output.resolve())


if __name__ == "__main__":
    main()
