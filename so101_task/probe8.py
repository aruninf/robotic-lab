"""probe8: iterative site-target auto-calibration using measured plate contacts.
Logic: whichever jaw plate touches the cube, translate the IK site target by
(cube_center - measured_contact) until BOTH plates straddle the cube."""
import numpy as np, mujoco
from pick_lib import Sim

DEG = np.radians
sim = Sim()
m, d = sim.m, sim.d
UP = np.array([0.0, 0.0, 1.0])
CUBE0 = np.array([0.16, 0.0])

lo, hi = sim.jnt_range[:, 0], sim.jnt_range[:, 1]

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

def grasp_contacts():
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if sim.cube_bid in (b1, b2) and sim.cube_bid != (b1 if b1 != sim.cube_bid else b2):
            other_b = b2 if b1 == sim.cube_bid else b1
            out.append((m.body(other_b).name, m.geom(g1).name if b1 == sim.cube_bid else m.geom(g2).name,
                        int(c.geom1) == g1 or True, np.array(c.pos)))
    return out

site_t = np.array([0.16, 0.0, 0.034])   # initial naive site target = cube center
REST = np.concatenate([DEG([0, 35, -55, -40, 0]), [0.0]])
for it in range(5):
    sim.reset(ctrl=REST)   # park arm bent AWAY from the cube before placing it
    sim.set_cube(pos=[CUBE0[0], CUBE0[1], 0.015])
    q = cem(site_t)
    Qg = np.append(q, 0.0)
    # staged top-down approach: hover above cube, then descend on a straight line
    hover = np.array([CUBE0[0], CUBE0[1], 0.15])
    q_hover = cem(hover, gens=8)
    sim.exec_ctrl(np.append(q_hover, 0.0), secs=0.9)
    line = sim.ik_line(hover, site_t, n=10, q_start=q_hover)
    for q in line:
        sim.exec_ctrl(np.append(q[:5], 0.0), secs=0.12)
    pre = sim.site_pos()
    # close
    sim.exec_ctrl(np.append(Qg[:5], 1.75), secs=0.5)
    sim.settle(0.4)
    cons = grasp_contacts()
    cube_c = sim.cube_pos()
    plate_c = [c[3] for c in cons if c[0] in ("gripper", "moving_jaw_so101_v1")]
    print(f"it{it}: contacts={[(c[0], np.round(c[3],3).tolist()) for c in cons]}")
    if not plate_c:
        print("   no plate contact at all; stop")
        break
    pc = np.mean(plate_c, axis=0)
    delta = cube_c - pc
    print(f"   plate@{np.round(pc,3)} cube@{np.round(cube_c,3)} delta={np.round(delta,3)}")
    # lift test
    ql = Qg.copy(); ql[1] += DEG(35); ql[2] -= DEG(35)
    sim.exec_ctrl(ql, secs=0.8); sim.settle(0.4)
    held = sim.cube_pos()[2] > 0.05
    print(f"   lift: cube_z={sim.cube_pos()[2]:.3f} held={held}")
    if held:
        print("   SUCCESS: hold achieved at site target", np.round(site_t, 4))
        break
    site_t = site_t + delta
print("final site target =", np.round(site_t, 4))
