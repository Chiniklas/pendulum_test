"""在 MuJoCo 中查看双摆，或用 unittest 验证三种驱动模式。"""

import argparse
from functools import partial
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np


# Also allow direct execution from outside the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pendulum_control.model import CONTROLLERS, DRIVEN_JOINTS, MODEL_PATH, build_model


def load_for_viewer(mode, controller=None):
    """Compile the on-disk XML on every viewer load or reload."""
    model = build_model(mode, controller)
    print(f"Loaded {MODEL_PATH} | {mode} | damping {model.dof_damping.tolist()} N·m·s/rad",
          flush=True)
    return model, mujoco.MjData(model)


class TestDoublePendulum(unittest.TestCase):
    def test_drive_modes(self):
        for mode, joints in DRIVEN_JOINTS.items():
            with self.subTest(mode=mode):
                model = build_model(mode)
                self.assertEqual(model.nv, 2)
                self.assertEqual(model.nu, len(joints))
                data = mujoco.MjData(model)
                for i, joint in enumerate(joints):
                    data.ctrl[:] = 0
                    data.ctrl[i] = 1
                    mujoco.mj_forward(model, data)
                    expected = np.zeros(model.nv)
                    expected[model.joint(joint).dofadr[0]] = 1
                    np.testing.assert_allclose(data.qfrc_actuator, expected)
                mujoco.mj_step(model, data)
                self.assertTrue(np.isfinite(data.qpos).all())


    def test_wheel_is_fixed_to_lower_link(self):
        model = build_model("fully_actuated")
        self.assertEqual((model.njnt, model.nq, model.nv), (2, 2, 2))
        lower = model.body("lower_link").id
        self.assertEqual(model.geom("tip_weight").bodyid[0], lower)
        self.assertEqual(model.site("tip_center").bodyid[0], lower)
        self.assertAlmostEqual(model.body_mass[lower], 1.10)

    def test_gravity_and_ground_contact(self):
        model = build_model("fully_actuated")
        np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
        data = mujoco.MjData(model)
        data.qpos[0] = 0.3
        mujoco.mj_forward(model, data)
        self.assertGreater(np.linalg.norm(data.qacc), 0.1)
        self.assertEqual(data.ncon, 0)

        # Raise only the test floor into the wheel's swing arc.
        spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
        spec.geom("ground").pos[2] = 0.055
        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[0] = 0.3
        ground = model.geom("ground").id
        wheel = model.geom("tip_weight").id
        for _ in range(600):
            mujoco.mj_forward(model, data)
            for i, contact in enumerate(data.contact):
                if {contact.geom1, contact.geom2} == {ground, wheel}:
                    force = np.zeros(6)
                    mujoco.mj_contactForce(model, data, i, force)
                    if force[0] > 0:
                        return
            mujoco.mj_step(model, data)
        self.fail("Wheel never produced a normal force on the raised floor")

    def test_free_swing_loses_energy(self):
        model = build_model("fully_actuated")
        model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        rest = sum(data.energy)
        data.qpos[:] = np.deg2rad([30, -15])
        mujoco.mj_forward(model, data)
        energies = [sum(data.energy) - rest]
        for _ in range(30):
            mujoco.mj_step(model, data, nstep=round(1 / model.opt.timestep))
            mujoco.mj_forward(model, data)
            energies.append(sum(data.energy) - rest)
        self.assertTrue(np.all(np.diff(energies) < 0))
        self.assertLess(energies[-1], 0.1 * energies[0])


if __name__ == "__main__":
    import mujoco.viewer

    parser = argparse.ArgumentParser(description="在 MuJoCo 查看器中展示双摆")
    parser.add_argument("--mode", choices=DRIVEN_JOINTS, default="fully_actuated")
    parser.add_argument("--controller", choices=CONTROLLERS, help="apply the controller torque limits")
    args = parser.parse_args()
    mujoco.viewer.launch(loader=partial(load_for_viewer, args.mode, args.controller))
