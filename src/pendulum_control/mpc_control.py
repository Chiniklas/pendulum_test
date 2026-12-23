"""Linear time-varying trajectory-tracking MPC with per-motor torque bounds."""

import numpy as np
from scipy.optimize import lsq_linear

from .swingup import linearize_steps, riccati_schedule, swingup_reference, tracking_weights


class MPCController:
    def __init__(self, model, task):
        self.dt = model.opt.timestep
        interval = task["control_interval_s"]
        self.stride = round(interval / self.dt)
        self.horizon = task["horizon_steps"]
        if self.stride < 1 or not np.isclose(interval, self.stride * self.dt):
            raise ValueError("control_interval_s must be a positive multiple of the simulation timestep")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("horizon_steps must be a positive integer")

        dynamics, self.reference, self.feedforward = swingup_reference(model, task)
        # Pad to the next control tick at the equilibrium if the horizon ends between ticks.
        fine_indices = np.arange(0, len(self.reference) + self.stride - 1, self.stride)
        self.states = self.reference[np.minimum(fine_indices, len(self.reference) - 1)]
        midpoint = np.minimum(fine_indices + self.stride / 2, len(self.feedforward) - 1)
        self.inputs = np.column_stack([np.interp(midpoint, np.arange(len(col)), col)
                                       for col in self.feedforward.T])
        predicted, self.A, self.B = linearize_steps(
            dynamics, self.states, self.inputs, self.dt, self.stride
        )
        next_states = np.vstack((self.states[1:], self.states[-1:]))
        self.defects = predicted - next_states
        Q, R = tracking_weights(task)
        _, costs = riccati_schedule(self.A, self.B, Q, R)
        self.terminal = np.linalg.cholesky(costs).transpose(0, 2, 1)
        self.state_weight = np.linalg.cholesky(Q).T
        self.input_weight = np.kron(np.eye(self.horizon), np.linalg.cholesky(R).T)
        self.limit = task["torque_limit_nm"]
        self.last_tick = -1
        self.command = np.zeros(model.nu)

    def __call__(self, data):
        tick = round(data.time / self.dt) // self.stride
        if tick == self.last_tick:
            return self.command
        last = len(self.states) - 1
        indices = np.minimum(tick + np.arange(self.horizon), last)
        error = np.r_[data.qpos, data.qvel] - self.states[indices[0]]
        error[:2] = np.arctan2(np.sin(error[:2]), np.cos(error[:2]))
        nu = len(self.command)

        # Eliminate predicted states. Each row block maps the entire sequence
        # of torque corrections to one future tracking error.
        influence = np.zeros((4, self.horizon * nu))
        blocks, residuals = [], []
        for j, k in enumerate(indices):
            error = self.A[k] @ error + self.defects[k]
            influence = self.A[k] @ influence
            influence[:, j*nu:(j+1)*nu] += self.B[k]
            weight = self.terminal[min(k + 1, last)] if j == self.horizon - 1 else self.state_weight
            blocks.append(weight @ influence)
            residuals.append(weight @ error)
        blocks.append(self.input_weight)
        residuals.append(np.zeros(self.horizon * nu))

        baseline = self.inputs[indices].ravel()
        solution = lsq_linear(np.vstack(blocks), -np.concatenate(residuals),
                              bounds=(-self.limit - baseline, self.limit - baseline),
                              method="bvls", tol=1e-8)
        if not solution.success:
            raise RuntimeError(f"MPC solve failed at {data.time:.3f} s: {solution.message}")
        self.command = np.clip(baseline[:nu] + solution.x[:nu], -self.limit, self.limit)
        self.last_tick = tick
        return self.command
