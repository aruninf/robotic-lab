"""probe6: physics-teaches-us test. Arm to DE grasp pose; sweep cube yaw + close;
lift; report holds. Prints jaw-contact geometry so we learn the closing axis."""
import numpy as np, mujoco
from pick_lib import Sim

DEG = np.radians
sim = Sim()
GRASP = np.array([0.16, 0.0, 0.034])
HOVER = np.array([0.16, 0.0, 0.10])

# deterministic-ish DE re-solve (same result as probe5)
from scipy.optimize import differential_evolution
m, d = sim.m, sim.d
lo, hi = sim.jnt_range[:, 0], sim.jnt_range[:, 1]
UP = np.array([0.0, 0.0, 1.0])

def kin(q5):
    d.qpos[:5] = q5
    mujoco.mj_forward(m, d)
    ax = sim.site_zaxis()
    return float(np.linalg.norm(GRASP - d.site_xpos[sim.sid]) + 0.15 * np.linalg.norm(np.cross(ax, UP)))

# CEM: sample from diagonal Gaussians, keep elites, shrink. No pools, no scipy.
rng = np.random.default_rng(1)
mu, sd = (lo + hi) / 2, (hi - lo) / 2
q5 = mu.copy()
for gen in range(12):
    X = np.clip(rng.normal(mu, sd, size=(300, 5)), lo, hi)
    F = np.array([kin(x) for x in X])
    idx = np.argsort(F)[:30]
    mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
    q5 = X[idx[0]]
r = type("R", (), {"x": q5})()
Q_GRASP = np.append(q5, 0.0)
d.qpos[:5] = q5
mujoco.mj_forward(m, d)
print("grasp q:", np.round(q5, 2), " pos_err %.1f mm" % (1000.0 * float(np.linalg.norm(GRASP - d.site_xpos[sim.sid]))))

def reset_all(yaw):
    sim.reset()
    sim.set_cube(pos=[0.16, 0, 0.015], quat=None)
    sim.set_cube_yaw(yaw)
    sim.fwd()

def contact_info():
    pts, names = [], []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if sim.cube_bid in (b1, b2):
            other = m.body(b2).name if b1 == sim.cube_bid else m.body(b1).name
            if other != "world":
                names.append(other)
                pts.append(np.array(c.pos))
    return names, pts

for yaw in [0, 30, 60, 90, 120, 150, 180]:
    reset_all(yaw)
    sim.exec_ctrl(Q_GRASP, secs=0.9)
    sim.settle(0.3)
    sim.exec_ctrl(np.append(Q_GRASP[:5], 1.75), secs=0.5)
    sim.settle(0.4)
    z0 = sim.cube_pos()[2]
    names, pts = contact_info()
    # lift: shoulder_lift +35 deg, elbow -35 deg (keeps grasp height-ish)
    qlift = Q_GRASP.copy()
    qlift[1] += DEG(35)
    qlift[2] -= DEG(35)
    sim.exec_ctrl(qlift, secs=0.8)
    sim.settle(0.4)
    zf = sim.cube_pos()[2]
    names2, _ = contact_info()
    print(f"yaw={yaw:3d}: contacts@close={set(names)} lift_z {z0:.3f}->{zf:.3f} held={zf>0.06} contacts@lift={set(names2)}")
