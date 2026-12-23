"""Run one controller/drive combination and archive its task and analysis."""

import argparse
from contextlib import nullcontext
import os
import time
from datetime import datetime
from pathlib import Path
import sys
import tempfile
import unittest

if __name__ == "__main__" and sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analysis.generate_gif import save_gif
from analysis.plot_trajectories import record_simulation, save_round_analysis
from pendulum_control.model import CONTROLLERS, DRIVEN_JOINTS, build_model, load_task
from pendulum_control.pid_control import PIDController
from pendulum_control.lqr_control import LQRController
from pendulum_control.mpc_control import MPCController


def run_round(controller, mode, results_dir, *, show_viewer=True):
    modes = tuple(DRIVEN_JOINTS) if mode == "all" else (mode,)
    results_dir.mkdir(parents=True, exist_ok=True)
    while True:
        started = datetime.now().astimezone()
        run_dir = results_dir / started.strftime("%Y%m%d_%H%M%S_%f")
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            continue
    for drive in modes:
        output = run_dir / drive
        simulate_mode(controller, drive, output, started, show_viewer, drive == modes[-1])
    return run_dir if mode == "all" else output


def simulate_mode(controller, mode, output, started, show_viewer, keep_window):
    task = load_task(controller, mode)
    model = build_model(mode, controller, task=task)
    task.update(controller=controller, drive_mode=mode, timestamp=started.isoformat(), timestep_s=model.opt.timestep,
                initial_velocity_rad_s=[0.0, 0.0])
    if controller == "pid":
        task["experiment"] = "joint-angle PID"
        control = PIDController(model, task)
    elif controller == "lqr":
        task["experiment"] = "trajectory-optimized TVLQR swing-up"
        control = LQRController(model, task)
    elif controller == "mpc":
        task["experiment"] = "constrained receding-horizon MPC swing-up"
        control = MPCController(model, task)
    else:
        task["experiment"] = "actuator limit check"
        task["test_input"] = {"torque_nm_per_motor": 8.0, "pulse_duration_s": 0.25}
        def control(data):
            pulse = task["test_input"]
            return pulse["torque_nm_per_motor"] if data.time < pulse["pulse_duration_s"] else 0.0

    data = mujoco.MjData(model)
    data.qpos[:] = np.deg2rad(task["initial_angles_deg"])
    mujoco.mj_forward(model, data)
    window = nullcontext(None)
    if show_viewer:
        from mujoco.viewer import launch_passive
        window = launch_passive(model, data)
    with window as viewer:
        start = time.monotonic()
        next_frame = 0.0

        def sync_viewer(state):
            nonlocal next_frame
            if state.time + 1e-10 >= next_frame and viewer.is_running():
                time.sleep(max(0.0, start + state.time - time.monotonic()))
                viewer.sync()
                next_frame += 1 / 60

        if viewer is not None:
            with viewer.lock():
                viewer.cam.lookat[:] = (0, 0, 1.1)
                viewer.cam.distance = 3.05
        trace = record_simulation(model, task["initial_angles_deg"], control, task["duration_s"],
                                  data=data, observe=sync_viewer if viewer is not None else None)
        reference = None
        if controller in ("lqr", "mpc"):
            indices = np.rint(trace.times / model.opt.timestep).astype(int).clip(0, len(control.reference) - 1)
            reference = np.column_stack((control.reference[indices], control.feedforward[indices]))
        archive_round(output, model, trace, task, controller, mode, reference=reference)
        print(output, flush=True)
        if viewer is not None and keep_window:
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)


def archive_round(output, model, trace, task, controller, mode, *, reference=None):
    task["simulated_duration_s"] = float(trace.times[-1])
    with tempfile.TemporaryDirectory(prefix=".round-", dir=output.parent) as temporary:
        temp = Path(temporary)
        save_round_analysis(temp, model, trace, task, controller, mode, reference=reference)
        save_gif(model, trace.times, trace.angles, temp / "simulation.gif")
        (temp / "task.yaml").write_text(yaml.safe_dump(task, sort_keys=False))
        temp.rename(output)



class TestController(unittest.TestCase):
    def test_motor_torques(self):
        for controller in CONTROLLERS:
            for mode, joints in DRIVEN_JOINTS.items():
                with self.subTest(controller=controller, mode=mode):
                    model = build_model(mode, controller)
                    data = mujoco.MjData(model)
                    for command in (-60.0, 60.0):
                        data.ctrl[:] = command
                        mujoco.mj_forward(model, data)
                        for joint in ("shoulder", "elbow"):
                            expected = command if controller == "pid" else np.clip(command, -5, 5)
                            if joint not in joints:
                                expected = 0.0
                            self.assertAlmostEqual(data.joint(joint).qfrc_actuator[0], expected)
                            case_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{joint}_motor_case")
                            self.assertEqual(case_id >= 0, joint in joints)
                            if case_id >= 0:
                                self.assertAlmostEqual(model.body_mass[case_id], .342)

    def test_swingup_with_bounded_actuator_torques(self):
        for method, controller_class in (("lqr", LQRController), ("mpc", MPCController)):
            for mode in DRIVEN_JOINTS:
                with self.subTest(method=method, mode=mode):
                    task = load_task(method, mode)
                    model = build_model(mode, method, task=task)
                    control = controller_class(model, task)
                    trace = record_simulation(model, task["initial_angles_deg"], control, task["duration_s"])
                    self.assertLessEqual(np.max(np.abs(trace.signals[:, :, 2])), task["torque_limit_nm"] + 1e-8)
                    self.assertLessEqual(np.max(np.abs(control.feedforward)), task["torque_limit_nm"])
                    if method == "mpc":
                        np.testing.assert_allclose(trace.requested, trace.signals[:, :, 2], atol=1e-8)
                        # Hold the first optimized input until the next control tick.
                        held = trace.requested[:-1].reshape(-1, control.stride, model.nu)
                        np.testing.assert_allclose(np.diff(held, axis=1), 0.0, atol=1e-12)
                    final = trace.times >= task["duration_s"] - 0.5
                    error = trace.angles[final] - np.deg2rad(task["target_angles_deg"])
                    self.assertLess(np.max(np.abs(error)), np.deg2rad(1.0))
                    self.assertLess(np.max(np.abs(trace.velocities[final])), 0.1)

    def test_pid_feedback(self):
        for mode, driven in DRIVEN_JOINTS.items():
            task = load_task("pid", mode)
            model = build_model(mode, "pid")
            controller = PIDController(model, task)
            data = mujoco.MjData(model)
            data.qpos[:] = np.deg2rad(task["target_angles_deg"])
            np.testing.assert_allclose(controller(data), np.zeros(len(driven)), atol=1e-12)
            data.qvel[:] = 1.0
            np.testing.assert_allclose(controller(data), [-task["gains"][j]["kd"] for j in driven])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=CONTROLLERS, default="pid")
    parser.add_argument("--mode", choices=(*DRIVEN_JOINTS, "all"), default="fully_actuated",
                        help="drive configuration (default: fully_actuated); all runs each mode in turn")
    parser.add_argument("-headless", "--headless", "--no-viewer", dest="headless", action="store_true",
                        help="run without opening the native viewer and save all analysis")
    args = parser.parse_args()
    run_round(args.controller, args.mode, ROOT / "results", show_viewer=not args.headless)
