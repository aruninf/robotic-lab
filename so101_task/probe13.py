"""probe13: side-channel grasp. Tool axis targeted horizontal (~x), fingers
opening vertically; descend vertically; roll sweep; lift; drop over bucket."""
import numpy as np, mujoco
from pick_lib import Sim

DEG = np.radians
sim = Sim()
m, d = sim.m, sim.d
lo, hi = sim.jnt_range[:, 0], sim.jnt_range[:, 1]
REST = np.concatenate([DEG([0, 35, -55, -40, 0]), [0.0]])
CUBE = np.array([0.16, 0.0])

def kin(q5, target, axis):
    d.qpos[:5] = q5
    mujoco.mj_forward(m, d)
    ax = sim.site_zaxis()
    return float(np.linalg.norm(target - d.site_xpos[sim.sid]) + 0.6 * np.linalg.norm(np.cross(ax, axis)))

def cem(target, axis, gens=10, n=250, seed=3):
    rng = np.random.default_rng(seed)
    mu, sd = (lo + hi) / 2, (hi - lo) / 2
    for _ in range(gens):
        X = np.clip(rng.normal(mu, sd, size=(n, 5)), lo, hi)
        F = np.array([kin(x, target, axis) for x in X])
        idx = np.argsort(F)[:25]
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
    return X[idx[0]], min(F)

def contacts():
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if sim.cube_bid in (b1, b2):
            other = b2 if b1 == sim.cube_bid else b1
            if other != 0:
                out.append((m.body(other).name, np.round(np.array(c.pos), 3).tolist()))
    return out

best = None
for axis, dx in [([ -1.0, 0, 0], +0.028), ([ 1.0, 0, 0], -0.028),
                 ([-1.0, 0, 0], +0.010), ([ 1.0, 0, 0], -0.010)]:
    axis = np.asarray(axis, float)
    grasp_t = np.array([CUBE[0] + dx, CUBE[1], 0.085])
    hover_t = grasp_t + np.array([0.0, 0.0, 0.08])
    for roll_deg in range(-150, 151, 30):
        sim.reset(ctrl=REST)
        sim.set_cube(pos=[0.16, 0.0, 0.085])
        qh, eh = cem(hover_t, axis, gens=9)
        qh[4] = DEG(roll_deg)
        # descend vertically keeping the solve's orientation family
        qg, eg = cem(grasp_t, axis, gens=9)
        qg[4] = DEG(roll_deg)
        if 1000 * min(eh, eg) > 8:
            continue
        sim.exec_ctrl(np.append(qh, 0.0), secs=0.7)
        for q in sim.ik_line(hover_t, grasp_t, n=8, q_start=qg):
            sim.exec_ctrl(np.append(q[:5], 0.0), secs=0.12)
        sim.settle(0.2)
        if np.linalg.norm(sim.cube_pos()[:2] - CUBE) > 0.012:
            continue
        sim.exec_ctrl(np.append(sim.d.qpos[:5], 1.75), secs=0.4)
        sim.settle(0.3)
        z0 = sim.cube_pos()[2]
        ql = sim.d.ctrl[:6].copy(); ql[1] += DEG(30); ql[2] -= DEG(30)
        sim.exec_ctrl(ql, secs=0.8)
        sim.settle(0.4)
        zf = sim.cube_pos()[2]
        held = zf > 0.10
        print(f"axis={np.array2string(np.round(axis,2))}, dx={dx*1000:+.0f}mm roll={roll_deg:+4d}: "
              f"kin_err {1000*min(eh,eg):4.1f}mm contacts={contacts()} z {z0:.3f}->{zf:.3f} held={held}", flush=True)
        if held and (best is None or zf > best[0]):
            best = (zf, axis, dx, roll_deg, sim.d.ctrl[:6].copy())

print()
if best is None:
    print("NO working side grasp found — scripted arm grip is beyond this session;")
    print("recommend manual teleoperation or RL/IL (this is what LeRobot does).", flush=True)
    raise SystemExit(0)

print("BEST:", best[:4], flush=True)
