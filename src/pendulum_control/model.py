"""Load double-pendulum geometry and select a controller and drive configuration."""

import math
from pathlib import Path

import mujoco
import yaml


MODEL_PATH = Path(__file__).resolve().parents[2] / "assets" / "double_pendulum.xml"
CONFIG_DIR = Path(__file__).resolve().parent / "config"
CONTROLLERS = ("pid", "lqr", "mpc", "energy_shaping")
DRIVEN_JOINTS = {
    "fully_actuated": ("shoulder", "elbow"),
    "pendubot": ("shoulder",),
    "acrobot": ("elbow",),
}


def load_task(controller, mode):
    if controller not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller}")
    task = yaml.safe_load((CONFIG_DIR / controller / "task.yaml").read_text())[mode]
    if tuple(task["driven_joints"]) != DRIVEN_JOINTS[mode]:
        raise ValueError(f"{controller}/{mode}: unexpected driven_joints")
    if controller != "pid":
        limit = task["torque_limit_nm"]
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("torque_limit_nm must be positive and finite")
    return task


def build_model(mode, controller=None, *, task=None):
    driven = DRIVEN_JOINTS[mode]
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    if controller is not None and task is None:
        task = load_task(controller, mode)
    for actuator in list(spec.actuators):
        joint = actuator.target
        if joint not in driven:
            spec.delete(actuator)
            spec.delete(spec.body(f"{joint}_motor_case"))
            spec.delete(spec.body(f"{joint}_motor_shaft"))
        elif controller == "pid":
            actuator.ctrllimited = False
            actuator.forcelimited = False
        elif controller is not None:
            limit = task["torque_limit_nm"]
            actuator.ctrlrange = [-limit, limit]
            actuator.forcerange = [-limit, limit]
            actuator.ctrllimited = True
            actuator.forcelimited = True
    if "elbow" not in driven:
        # Without the motor between the plates, the two eyes share the short pin.
        spec.body("lower_link").pos[1] = 0
    if "shoulder" not in driven:
        journal = spec.geom("wall_standoff")
        journal.pos[1] = .0605
        journal.size[1] = .0485
    return spec.compile()
