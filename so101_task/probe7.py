"""probe7: gripper micro-diagnostics. Is the jaw over/under-rotating at close?"""
import numpy as np, mujoco
from scipy.optimize import differential_evolution
from pick_lib import Sim

DEG = np.radians
sim = Sim()
m, d = sim.m, sim.d
GRASP = np.array([0.16, 0.0, 0.034])
UP = np.array([0.0, 0.0, 1.0])
lo, hi = sim.jnt_range[:, 0], sim.jnt_range[:, 1]

def kin(q5):
    d.qpos[:5] = q5
    mujoco.mj_forward(m, d)
    ax = sim.site_zaxis()
    return float(np.linalg.norm(GRASP - d.site_xpos[sim.sid]) + 0.15 * np.linalg.norm(np.cross(ax, UP)))

rng = np.random.default_rng(1)
mu, sd = (lo + hi) / 2, (hi - lo) / 2
q5 = mu.copy()
for gen in range(12):
    X = np.clip(rng.normal(mu, sd, size=(300, 5)), lo, hi)
    F = np.array([kin(x) for x in X])
    idx = np.argsort(F)[:30]
    mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
    q5 = X[idx[0]]
Q_GRASP = np.append(q5, 0.0)

# jaw body info for angle reporting
jaw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
print("itering d.qpos[5] (gripper hinge) & jaw world pose during close sweep")
sim.reset(cam:=None) if False else sim.reset()
sim.set_cube(pos=[0.16, 0, 0.015])
sim.exec_ctrl(Q_GRASP, secs=0.9)
sim.settle(0.3)
sim.d.ctrl[5] = -0.17
sim.settle(0.3)

for c in [-0.17, 0.2, 0.5, 0.8, 1.1, 1.4, 1.75]:
    sim.d.ctrl[5] = c
    sim.settle(0.35)
    jaw_xpos = np.round(d.xpos[jaw_bid], 3)
    contacts = sorted(set((m.body(int(m.geom_bodyid[g1])).name, m.body(int(m.geom_bodyid[g2])).name)
                          for i in range(d.ncon)
                          for g1, g2 in [(int(d.contact[i].geom1), int(d.contact[i].geom2))]
                          if sim.cube_bid in (int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2]))))
    print(f"ctrl={c:5.2f} jaw_qpos={d.qpos[5]:6.3f} rad  cube_z={sim.cube_pos()[2]:.4f}  contacts={contacts}  jaw_xyz={jaw_xpos}")
