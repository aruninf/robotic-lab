"""SO-101 first demo: the arm runs a small motion loop while you watch.
Run:  .venv/bin/mjpython demo_wave.py   (Linux: python demo_wave.py)   (a viewer window opens; close it to stop)
Change the numbers in `plan` below and re-run. That is programming a robot.
"""
import numpy as np, mujoco, mujoco.viewer

m = mujoco.MjModel.from_xml_path("models/SO-ARM100/Simulation/SO101/scene.xml")
d = mujoco.MjData(m)
deg = np.radians  # everything below is written in degrees, like the.LEGO manuals

# joints: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
# gripper: += close, could be inverse; just watch the jaw move
plan = [
    ([0, 0, 0, 0, 0, 0],        1.0),   # home
    ([45, -20, 30, 0, 0, 0],    1.2),   # reach to the right
    ([-45, -20, 30, 0, 0, 0],   1.2),   # reach to the left
    ([0, -20, 30, -60, 0, 0],   1.0),   # curl the wrist...
    ([0, -20, 30, -60, 0, 1.4], 0.5),   # ...and grip
    ([0, -20, 30, -60, 0, 0.0], 0.5),   # release
    ([0, 0, 0, 0, 0, 0],        1.0),   # back home
]
lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]

with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
        for target, secs in plan:
            goal = np.clip(np.array(target), lo, hi)
            start, t0 = d.ctrl.copy(), 0.0
            while t0 < secs and v.is_running():
                t0 = min(secs, t0 + 0.01)
                d.ctrl[:] = start + (goal - start) * (t0 / secs)  # glide to goal
                mujoco.mj_step(m, d)
                v.sync()
