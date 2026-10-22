"""Self-check: load the SO-101 scene, assert structure, step the physics."""
import numpy as np, mujoco, sys
path = "models/SO-ARM100/Simulation/SO101/scene.xml"
m = mujoco.MjModel.from_xml_path(path)
d = mujoco.MjData(m)
joints = [m.joint(i).name for i in range(m.njnt)]
acts   = [m.actuator(i).name for i in range(m.nu)]
assert joints == ["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"], joints
assert len(acts) == 6, acts
for i in range(m.njnt):
    lo, hi = m.jnt_range[i]
    print(f"{m.joint(i).name:14s} {np.degrees(lo):7.1f} ... {np.degrees(hi):7.1f} deg")
mujoco.mj_step(m, d)
for _ in range(1000): mujoco.mj_step(m, d)
print(f"\nnq={m.nq} nu={m.nu} nv={m.nv}; 1000 steps OK, no SantoNaN")
assert np.all(np.isfinite(d.qpos)), "qpos diverged"
print("assert: simulation stable")
