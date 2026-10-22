"""probe9: sweep wrist_roll at the grasp pose; find values that get BOTH plates
on the cube's side faces; then lift-test them."""
import numpy as np, mujoco
from pick_lib import Sim

DEG = np.radians
sim = Sim()
m, d = sim.m, sim.d
UP = np.array([0.0, 0.0, 1.0])
lo, hi = sim.jnt_range[:, 0], sim.jnt_range[:, 1]
GRASP = np.array([0.16, 0.0, 0.034])
HOVER = np.array([0.16, 0.0, 0.15])
REST = np.concatenate([DEG([0, 35, -55, -40, 0]), [0.0]])

def kin(q5, target):
    d.qpos[:5] = q5
    mujoco.mj_forward(m, d)
    ax = sim.site_zaxis()
    return float(np.linalg.norm(target - d.site_xpos[sim.sid]) + 0.15 * np.linalg.norm(np.cross(ax, UP)))

def cem(target, gens=10, n=250):
    rng = np.random.default_rng(1)
    mu, sd = (lo + hi) / 2, (hi - lo) / 2
    for _ in range(gens):
        X = np.clip(rng.normal(mu, sd, size=(n, 5)), lo, hi)
        F = np.array([kin(x, target) for x in X])
        idx = np.argsort(F)[:25]
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
    return X[idx[0]]

def cube_pair_contacts():
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        names = {m.body(b).name for b in (b1, b2)}
        if sim.cube_bid in (b1, b2):
            out |= names - {"world"}
    return out

def run_roll(roll_rad):
    sim.reset(ctrl=REST)
    sim.set_cube(pos=[0.16, 0.0, 0.015])
    q_hover = cem(HOVER, gens=8)
    q_hover[4] = roll_rad
    sim.exec_ctrl(np.append(q_hover, 0.0), secs=0.8)
    line = sim.ik_line(HOVER, GRASP, n=8, q_start=q_hover)
    for q in line:
        sim.exec_ctrl(np.append(q[:5], 0.0), secs=0.12)
    sim.settle(0.2)
    cube_ok = np.linalg.norm(sim.cube_pos()[:2] - [0.16, 0]) < 0.01
    sim.exec_ctrl(np.append(sim.d.qpos[:6], 1.75)[0:6], secs=0.4)
    sim.exec_ctrl(np.append(sim.d.qpos[:6][:5], 1.75), secs=0.4)
    sim.settle(0.3)
    pre_names = cube_pair_contacts()
    pre_cube = sim.cube_pos().copy()
    ql = sim.d.ctrl[:6].copy()
    ql[1] += DEG(35); ql[2] -= DEG(35)
    sim.exec_ctrl(ql, secs=0.8)
    sim.settle(0.4)
    post = sim.cube_pos()
    return dict(pre=sorted(pre_names), cube_ok=cube_ok,
                pre_cube=np.round(pre_cube, 3).tolist(),
                post_cube=np.round(post, 3).tolist(),
                held=float(post[2]) > 0.05)

for roll_deg in [-140, -100, -60, -30, 0, 30, 60, 100, 140]:
    r = run_roll(roll_deg)
    print(f"roll={roll_deg:+4d}: cube_ok={r['cube_ok']!s:5} contacts={r['pre']} "
          f"cube@pre={r['pre_cube']} -> z@post={r['post_cube'][2]:.3f} held={r['held']}")
