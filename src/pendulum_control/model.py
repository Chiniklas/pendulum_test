"""各驱动模式共用的 MuJoCo 双摆模型。"""

from pathlib import Path

import mujoco


MODEL_PATH = Path(__file__).resolve().parents[2] / "assets" / "double_pendulum.xml"
DRIVEN_JOINTS = {
    "fully_actuated": ("shoulder", "elbow"),
    "pendubot": ("shoulder",),
    "acrobot": ("elbow",),
}


def build_model(mode):
    driven = DRIVEN_JOINTS[mode]
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    for actuator in list(spec.actuators):
        if actuator.target not in driven:
            spec.delete(actuator)
    return spec.compile()
