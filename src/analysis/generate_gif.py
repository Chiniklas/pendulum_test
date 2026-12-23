"""Render a saved controller round as a MuJoCo animation."""

import argparse
import os
from pathlib import Path
import sys

if __name__ == "__main__" and sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pendulum_control.model import DRIVEN_JOINTS, build_model


def save_gif(model, times, angles, path):
    """Render the recorded poses at 20 fps without re-running the dynamics."""
    frame_dt = 0.05
    frame_times = np.append(np.arange(0, times[-1], frame_dt), times[-1])
    indices = np.searchsorted(times, frame_times).clip(0, len(times) - 1)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.lookat[:] = (0, 0, 1.1)
    camera.distance = 3.05
    frames = []
    with mujoco.Renderer(model, height=400, width=520) as renderer:
        for i in indices:
            data.qpos[:] = angles[i]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frame = Image.fromarray(renderer.render())
            frames.append(frame.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=50,
                   loop=0, optimize=False, disposal=1)


def render_folder(folder):
    task = yaml.safe_load((folder / "task.yaml").read_text())
    model = build_model(task["drive_mode"], task["controller"], task=task)
    data = np.genfromtxt(folder / "trace.csv", delimiter=",", names=True)
    angles = np.column_stack((data["shoulder_angle_rad"], data["elbow_angle_rad"]))
    save_gif(model, data["time_s"], angles, folder / "simulation.gif")
    print(folder / "simulation.gif")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_dir", type=Path)
    folder = parser.parse_args().round_dir
    if (folder / "trace.csv").is_file():
        render_folder(folder)
    else:
        modes = [folder / mode for mode in DRIVEN_JOINTS if (folder / mode / "trace.csv").is_file()]
        if not modes:
            parser.error(f"No archived traces in {folder}")
        for mode_folder in modes:
            render_folder(mode_folder)
