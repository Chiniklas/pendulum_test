"""Shared swing-up reference, discrete dynamics and quadratic tracking costs."""

import casadi as ca
import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import solve_discrete_are


def planar_dynamics(model):
    """Identify the standard two-link equations from this mode's compiled MuJoCo model."""
    data = mujoco.MjData(model)
    mass = np.empty((2, 2))
    data.qpos[:] = [np.pi / 2, 0]
    mujoco.mj_forward(model, data)
    gravity_total, gravity_lower = data.qfrc_bias.copy()
    mujoco.mj_fullM(model, data, mass)
    lower_inertia = mass[1, 1]
    coupling = mass[0, 1] - lower_inertia
    upper_inertia = mass[0, 0] - 2 * coupling

    x = ca.SX.sym("state", 4)
    u = ca.SX.sym("torque", model.nu)
    q1, q2, v1, v2 = ca.vertsplit(x)
    c = coupling * ca.cos(q2)
    s = coupling * ca.sin(q2)
    inertia = ca.vertcat(ca.horzcat(upper_inertia + 2*c, lower_inertia + c),
                         ca.horzcat(lower_inertia + c, lower_inertia))
    gravity2 = gravity_lower * ca.sin(q1 + q2)
    gravity = ca.vertcat((gravity_total - gravity_lower) * ca.sin(q1) + gravity2, gravity2)
    coriolis = ca.vertcat(-s * v2 * (2*v1 + v2), s * v1**2)
    torque = ca.SX.zeros(2)
    for i, joint in enumerate(model.actuator_trnid[:, 0]):
        torque[int(model.jnt_dofadr[joint])] = u[i]
    acceleration = ca.solve(inertia, torque - gravity - coriolis - ca.DM(model.dof_damping) * x[2:])
    return ca.Function("dynamics", [x, u], [ca.vertcat(x[2:], acceleration)])


def plan_swingup(dynamics, initial, target, nu, horizon, torque_limit, intervals, seed_swings):
    """Hermite-Simpson collocation with a hard terminal state and bounded motor torques."""
    opt = ca.Opti()
    state = opt.variable(4, intervals + 1)
    torque = opt.variable(nu, intervals + 1)
    h = horizon / intervals
    left, right = state[:, :-1], state[:, 1:]
    u0, u1 = torque[:, :-1], torque[:, 1:]
    f0, f1 = dynamics(left, u0), dynamics(right, u1)
    mid = (left + right) / 2 + h * (f0 - f1) / 8
    fmid = dynamics(mid, (u0 + u1) / 2)
    opt.subject_to(right - left == h * (f0 + 4*fmid + f1) / 6)
    opt.subject_to(state[:, 0] == initial)
    opt.subject_to(state[:, -1] == target)
    opt.subject_to(torque[:, -1] == 0)
    opt.subject_to(opt.bounded(-torque_limit, torque, torque_limit))
    opt.minimize(h * (ca.sumsqr(torque) + 0.02 * ca.sumsqr(state[2:, :])) +
                 0.02 / h * ca.sumsqr(u1 - u0))
    times = np.linspace(0, horizon, intervals + 1)
    phase = times / horizon
    blend = phase**2 * (3 - 2*phase)
    guess = initial[:2, None] + (target[:2] - initial[:2])[:, None] * blend
    envelope = np.sin(np.pi * phase)**2
    guess[0] += 1.8 * envelope * np.sin(2*np.pi*seed_swings*phase)
    guess[1] -= 2.5 * envelope * np.sin(2*np.pi*seed_swings*phase)
    opt.set_initial(state, np.vstack((guess, np.gradient(guess, times, axis=1))))
    opt.solver("ipopt", {"expand": True, "print_time": False},
               {"print_level": 0, "sb": "yes", "max_iter": 650, "tol": 1e-6})
    sol = opt.solve()
    return times, np.asarray(sol.value(state)).T, np.asarray(sol.value(torque)).reshape(nu, -1).T


def swingup_reference(model, task):
    dt = model.opt.timestep
    initial = np.r_[np.deg2rad(task["initial_angles_deg"]), [0., 0.]]
    target = np.r_[np.deg2rad(task["target_angles_deg"]), [0., 0.]]
    dynamics = planar_dynamics(model)
    if np.linalg.norm(np.asarray(dynamics(target, np.zeros(model.nu)))) > 1e-6:
        raise ValueError("Swing-up terminal target must be an unforced equilibrium")
    horizon = task["swingup_duration_s"]
    if not 0 < horizon < task["duration_s"]:
        raise ValueError("swingup_duration_s must be inside the simulation duration")
    try:
        t, x, u = plan_swingup(dynamics, initial, target, model.nu, horizon,
                               0.96 * task["torque_limit_nm"], task["planning_intervals"],
                               task["seed_swings"])
    except RuntimeError as err:
        raise RuntimeError(f"No feasible swing-up plan found for {task['driven_joints']} "
                           f"in {horizon:g} s with the configured initial guess") from err

    count = round(horizon / dt)
    fine_t = np.arange(count + 1) * dt
    slopes = np.asarray(dynamics(x.T, u.T)).T
    reference = CubicHermiteSpline(t, x, slopes)(np.clip(fine_t, 0, horizon))
    feedforward = np.column_stack([np.interp(fine_t, t, col) for col in u.T])
    reference[-1] = target
    feedforward[-1] = 0

    return dynamics, reference, feedforward


def tracking_weights(task):
    state_keys = ("shoulder_angle", "elbow_angle", "shoulder_rate", "elbow_rate")
    Q = np.diag([task["state_weights"][key] for key in state_keys])
    R = np.diag([task["input_weights"][key] for key in task["driven_joints"]])
    return Q, R


def linearize_steps(dynamics, states, inputs, dt, substeps=1):
    """Predict and differentiate a held input over one or more simulator RK4 steps."""
    nu = inputs.shape[1]
    z, v = ca.SX.sym("state", 4), ca.SX.sym("input", nu)
    step = z
    for _ in range(substeps):
        k1 = dynamics(step, v)
        k2 = dynamics(step + dt/2*k1, v)
        k3 = dynamics(step + dt/2*k2, v)
        k4 = dynamics(step + dt*k3, v)
        step = step + dt/6*(k1 + 2*k2 + 2*k3 + k4)
    evaluate = ca.Function("linearize", [z, v], [step, ca.jacobian(step, z), ca.jacobian(step, v)])
    predicted, a, b = evaluate(states.T, inputs.T)
    A = np.asarray(a).reshape(4, -1, 4).transpose(1, 0, 2)
    B = np.asarray(b).reshape(4, -1, nu).transpose(1, 0, 2)
    return np.asarray(predicted).T, A, B


def riccati_schedule(A, B, Q, R):
    """Unconstrained tracking gains and cost-to-go at each reference sample."""
    costs = np.empty_like(A)
    gains = np.empty((len(A), R.shape[0], Q.shape[0]))
    P = solve_discrete_are(A[-1], B[-1], Q, R)
    for i in reversed(range(len(A))):
        K = np.linalg.solve(R + B[i].T @ P @ B[i], B[i].T @ P @ A[i])
        closed = A[i] - B[i] @ K
        P = Q + K.T @ R @ K + closed.T @ P @ closed
        gains[i], costs[i] = K, P
    return gains, costs
