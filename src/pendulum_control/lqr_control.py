"""Time-varying LQR for double-pendulum swing-up and upright balance."""

import numpy as np

from .swingup import linearize_steps, riccati_schedule, swingup_reference, tracking_weights


class LQRController:
    """Track a feasible swing-up trajectory, then balance at the upright equilibrium."""

    def __init__(self, model, task):
        self.dt = model.opt.timestep
        dynamics, self.reference, self.feedforward = swingup_reference(model, task)
        _, A, B = linearize_steps(dynamics, self.reference, self.feedforward, self.dt)
        Q, R = tracking_weights(task)
        self.gains, _ = riccati_schedule(A, B, Q, R)

    def __call__(self, data):
        i = min(round(data.time / self.dt), len(self.reference) - 1)
        error = np.r_[data.qpos, data.qvel] - self.reference[i]
        error[:2] = np.arctan2(np.sin(error[:2]), np.cos(error[:2]))
        return self.feedforward[i] - self.gains[i] @ error
