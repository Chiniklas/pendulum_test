"""Joint-space PID torque control for the actuated joints of the double pendulum."""

import numpy as np


class PIDController:
    def __init__(self, model, task):
        joint_ids = model.actuator_trnid[:, 0]
        self.qindex = model.jnt_qposadr[joint_ids]
        self.vindex = model.jnt_dofadr[joint_ids]
        self.dt = model.opt.timestep
        joint_names = [model.joint(int(j)).name for j in joint_ids]
        self.kp, self.ki, self.kd = np.array([
            [task["gains"][name][key] for name in joint_names]
            for key in ("kp", "ki", "kd")
        ], dtype=float)
        self.target = np.deg2rad(task["target_angles_deg"])[self.qindex]
        self.integral = np.zeros(model.nu)

    def __call__(self, data):
        delta = self.target - data.qpos[self.qindex]
        error = np.arctan2(np.sin(delta), np.cos(delta))
        torque = self.kp * error + self.ki * self.integral - self.kd * data.qvel[self.vindex]
        self.integral += error * self.dt
        return torque
