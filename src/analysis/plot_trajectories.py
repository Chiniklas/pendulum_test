"""Plot joint measurements and XZ paths for one double-pendulum simulation."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import sys

from matplotlib.figure import Figure
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pendulum_control.model import CONTROLLERS, DRIVEN_JOINTS, build_model


@dataclass
class Trace:
    times: np.ndarray
    signals: np.ndarray
    paths: np.ndarray
    angles: np.ndarray
    velocities: np.ndarray
    requested: np.ndarray


def record_simulation(model, initial_deg, control, duration, *, data=None, observe=None):
    if data is None:
        data = mujoco.MjData(model)
    data.qpos[:] = np.deg2rad(initial_deg)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    joint_ids = model.actuator_trnid[:, 0]
    tip_id = model.site("tip_center").id
    count = math.ceil(duration / model.opt.timestep) + 1
    times = np.empty(count)
    # Rows are samples. Columns follow the model's actuator order.
    signals = np.empty((count, model.nu, 3))
    paths = np.empty((count, model.nu + 1, 2))
    angles = np.empty((count, model.nq))
    velocities = np.empty((count, model.nv))
    requested = np.empty((count, model.nu))
    for sample in range(count):
        data.ctrl[:] = control(data)
        requested[sample] = data.ctrl
        angles[sample] = data.qpos
        velocities[sample] = data.qvel
        mujoco.mj_forward(model, data)
        times[sample] = data.time
        signals[sample, :, 0] = data.qpos[model.jnt_qposadr[joint_ids]]
        signals[sample, :, 1] = data.qvel[model.jnt_dofadr[joint_ids]]
        signals[sample, :, 2] = data.qfrc_actuator[model.jnt_dofadr[joint_ids]]
        paths[sample, :-1] = data.xanchor[joint_ids][:, [0, 2]]
        paths[sample, -1] = data.site_xpos[tip_id, [0, 2]]
        if observe is not None:
            observe(data)
        if sample + 1 < count:
            mujoco.mj_step(model, data)
    return Trace(times, signals, paths, angles, velocities, requested)


def simulate(model, initial_deg, torques, duration):
    trace = record_simulation(model, initial_deg, lambda data: torques, duration)
    return trace.times, trace.signals, trace.paths


def plot_trajectories(model, times, signals, paths):
    fig = Figure(figsize=(13, 6.6), layout="constrained")
    grid = fig.add_gridspec(3, 3, width_ratios=(1.65, 0.65, 1.05))
    axes = [fig.add_subplot(grid[row, 0]) for row in range(3)]
    spatial = fig.add_subplot(grid[:, 2])
    colors = {"shoulder": "#bd4829", "elbow": "#13778b", "tip": "#936623"}
    labels = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    units = ("Angle (rad)", "Velocity (rad/s)", "Motor torque (N·m)")
    for k, (ax, unit) in enumerate(zip(axes, units)):
        key = fig.add_subplot(grid[k, 1])
        key.set_axis_off()
        if k == 0:
            key.set_title("Peak value @ time", fontsize=10, loc="left")
        for i, label in enumerate(labels):
            values = signals[:, i, k]
            color = colors[label]
            ax.plot(times, values, color=color, label=label)
            y = 0.88 - i * 0.49
            key.text(0, y, label, color=color, weight="bold", transform=key.transAxes)
            # Mark each signed extreme at its first sample, including endpoints.
            for j, (index, marker, sign) in enumerate(((np.argmax(values), "^", 1),
                                                       (np.argmin(values), "v", -1))):
                value = values[index]
                if sign * value <= 0:
                    continue
                t = times[index]
                ax.plot(t, value, marker=marker, markersize=7, color=color,
                        markeredgecolor="white", markeredgewidth=0.7, zorder=4)
                row = y - 0.15 * (j + 1)
                key.plot(0.035, row, marker=marker, color=color, markersize=6,
                         transform=key.transAxes)
                key.text(0.115, row, f"{value:.4g} @ {t:.3f} s", va="center",
                         fontsize=9, transform=key.transAxes)
            if np.all(values == 0):
                key.text(0.115, y - 0.15, "0 throughout", va="center",
                         fontsize=9, transform=key.transAxes)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.2)
        ax.margins(y=0.12)
    axes[0].set_title("Motor measurements")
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


def save_round_analysis(output, model, trace, task, controller, mode, *, reference=None):
    """Export the exact samples used for this round, including passive-joint motion."""
    joint_names = [model.joint(i).name for i in range(model.njnt)]
    driven = task["driven_joints"]
    columns = {"time_s": trace.times}
    for i, name in enumerate(joint_names):
        columns[f"{name}_angle_rad"] = trace.angles[:, i]
        columns[f"{name}_velocity_rad_s"] = trace.velocities[:, i]
    for i, name in enumerate(driven):
        columns[f"{name}_requested_nm"] = trace.requested[:, i]
        columns[f"{name}_applied_nm"] = trace.signals[:, i, 2]
    for i, name in enumerate([*driven, "tip"]):
        columns[f"{name}_x_m"] = trace.paths[:, i, 0]
        columns[f"{name}_z_m"] = trace.paths[:, i, 1]
    if reference is not None:
        for i, name in enumerate(joint_names):
            columns[f"{name}_reference_angle_rad"] = reference[:, i]
            columns[f"{name}_reference_velocity_rad_s"] = reference[:, model.nq + i]
        for i, name in enumerate(driven):
            columns[f"{name}_feedforward_nm"] = reference[:, model.nq + model.nv + i]
    np.savetxt(output / "trace.csv", np.column_stack(list(columns.values())),
               delimiter=",", header=",".join(columns), comments="", fmt="%.10g")
    fig = plot_trajectories(model, trace.times, trace.signals, trace.paths)
    fig.suptitle(f"{controller.upper()}  /  {mode}  /  {task['experiment']}")
    fig.savefig(output / "trajectories.png", dpi=150)
    if controller in ("pid", "lqr", "mpc"):
        fig = Figure(figsize=(9, 5), layout="constrained")
        for i, name in enumerate(joint_names):
            ax = fig.add_subplot(2, 1, i + 1)
            role = "driven" if name in driven else "passive"
            ax.plot(trace.times, np.rad2deg(trace.angles[:, i]), label=f"{name} ({role})")
            if reference is not None:
                ax.plot(trace.times, np.rad2deg(reference[:, i]), ls="--", color="#3a936c", label="planned")
            ax.axhline(task["target_angles_deg"][i], color="#ac512e", ls="--", label="upright reference")
            ax.set_ylabel("Angle (deg)")
            ax.grid(alpha=0.2)
            ax.legend()
        ax.set_xlabel("Time (s)")
        fig.suptitle(f"{task['experiment']}  /  {mode}")
        fig.savefig(output / "joint_tracking.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=DRIVEN_JOINTS, default="fully_actuated")
    parser.add_argument("--controller", choices=CONTROLLERS, help="apply the controller torque limits")
    parser.add_argument("--duration", type=float, default=8, help="simulation time in seconds")
    parser.add_argument("--initial-deg", type=float, nargs=2, metavar=("SHOULDER", "ELBOW"),
                        default=(30, -15), help="initial joint angles in degrees")
    parser.add_argument("--torques", nargs="+", type=float,
                        help="constant torque in N·m per active motor, shoulder before elbow")
    parser.add_argument("--output", type=Path, help="output PNG path")
    args = parser.parse_args()
    model = build_model(args.mode, args.controller)
    torques = args.torques if args.torques is not None else [0.] * model.nu
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    if len(torques) != model.nu:
        parser.error(f"{args.mode} needs {model.nu} torque value(s)")
    if not np.isfinite([*args.initial_deg, *torques]).all():
        parser.error("angles and torques must be finite")
    limited = model.actuator_ctrllimited.astype(bool)
    if np.any(limited & ((torques < model.actuator_ctrlrange[:, 0]) | (torques > model.actuator_ctrlrange[:, 1]))):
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
