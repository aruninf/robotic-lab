"""probe12: at one candidate grip pose, print everything that matters:
site axis (fingers up or down?), plate contact locations/normals, lift trace."""
import numpy as np, mujoco
from pick_lib import Sim

DEG = np.radians
sim = Sim()
m, d = sim.m, sim.d
UP = np.array([0.0, 0.0, 1.0])
lo, hi = sim.jnt_range[:, 0], sim.jnt_range[:, 1]
GRASP = np.array([0.16, 0.0, 0.085])
REST = np.concatenate([DEG([0, 35, -55, -40, 0]), [0.0]])

def kin(q5, target):
    d.qpos[:5] = q5
    mujoco.mj_forward(m, d)
    ax = sim.site_zaxis()
    return float(np.linalg.norm(target - d.site_xpos[sim.sid]) + 0.15 * np.linalg.norm(np.cross(ax, UP)))

def cem(target, gens=10, n=250, seed=1):
    rng = np.random.default_rng(seed)
    mu, sd = (lo + hi) / 2, (hi - lo) / 2
    for _ in range(gens):
        X = np.clip(rng.normal(mu, sd, size=(n, 5)), lo, hi)
        F = np.array([kin(x, target) for x in X])
        idx = np.argsort(F)[:25]
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
    return X[idx[0]], min(F)

Q0, err = cem(GRASP, gens=12, seed=1)
d.qpos[:5] = Q0
mujoco.mj_forward(m, d)
ax = sim.site_zaxis()
print("cem grasp q:", np.round(Q0, 2))
print("site pos   :", np.round(d.site_xpos[sim.sid], 4))
print("site z-axis:", np.round(ax, 3), " dot(UP)=", round(float(ax @ UP), 3), " dot(DOWN)=", round(float(-ax @ UP), 3))

def dump(stage):
    mujoco.mj_forward(m, d)
    cube = sim.cube_pos()
    cons = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if sim.cube_bid in (b1, b2):
            other = b2 if b1 == sim.cube_bid else b1
            body = m.body(other).name
            if body != "world":
                nrm = np.array([c.frame[0], c.frame[1], c.frame[2]])
                cons.append((body, np.round(np.array(c.pos), 3).tolist(), np.round(nrm, 2).tolist()))
    print(f"-- {stage}: cube={np.round(cube, 3)} contacts={cons}")

sim.reset(ctrl=REST)
sim.set_cube(pos=[0.16, 0.0, 0.085])
sim.exec_ctrl(np.append(Q0, 0.0), secs=0.7)
dump("after glide")
sim.exec_ctrl(np.append(Q0, 1.75), secs=0.4)
dump("after close")
jaw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
print("moving jaw:",
      "\n  xpos", np.round(d.xpos[jaw_bid], 3),
      "\n  xmat", np.round(d.xmat[jaw_bid].reshape(3, 3), 2),
      "\n  hinge q", round(float(d.qpos[5]), 3))
for t in np.linspace(0, 1, 6):
    ql = np.array(sim.d.ctrl[:6])
    ql[1] += DEG(30) * t / 5 * 0.5
    ql[2] -= DEG(30) * t / 5 * 0.5
    sim.exec_ctrl(ql, secs=0.15)
    dump(f"lift t={t:.2f}")
