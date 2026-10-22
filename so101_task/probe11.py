"""probe11: physics-space grid search. Base pose = CEM kinematic solution at the
cube; perturb wrist_flex / roll / depth; descend straight, close, lift; score.
Goal: find ONE config that grips, lifts, and doesn't smear the cube away."""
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

def cem(target, gens=10, n=250):
    rng = np.random.default_rng(1)
    mu, sd = (lo + hi) / 2, (hi - lo) / 2
    for _ in range(gens):
        X = np.clip(rng.normal(mu, sd, size=(n, 5)), lo, hi)
        F = np.array([kin(x, target) for x in X])
        idx = np.argsort(F)[:25]
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
    return X[idx[0]], min(F)

BASE, base_err = cem(GRASP, gens=10)
print("base kin q:", np.round(BASE, 2), "kin_err %.1f mm-equiv" % (1000.0 * base_err))

def try_cfg(dwf, droll, ddepth):
    """descend from REST with base pose + perturb, close, lift; returns metrics."""
    q = BASE.copy()
    q[3] += DEG(dwf)
    q[4] += DEG(droll)
    # re-center site with a micro CEM after perturb (fast, 4 gens)
    mu, sd = (lo + hi) / 2, (hi - lo) / 2
    tgt = np.array([0.16, 0.0, 0.085 + ddepth])
    for _ in range(6):
        X = np.clip(rng.normal(q, np.full(5, DEG(8)), size=(120, 5)), lo, hi)
        F = np.array([kin(x, tgt) for x in X])
        idx = np.argsort(F)[:20]
        mu = X[idx].mean(0); sd = X[idx].std(0) + 1e-3
    q = X[idx[0]]
    sim.reset(ctrl=REST)
    sim.set_cube(pos=[0.16, 0.0, 0.085])
    sim.exec_ctrl(np.append(q, 0.0), secs=0.7)      # direct glide (no IK scattering)
    sim.settle(0.2)
    ok_arrays = np.linalg.norm(sim.cube_pos()[:2] - [0.16, 0]) < 0.01
    sim.exec_ctrl(np.append(q, 1.75), secs=0.4)
    sim.settle(0.3)
    ncontact = sim.count_gripper_touch()
    z0 = sim.cube_pos()[2]
    ql = np.append(q, 1.75); ql[1] += DEG(35); ql[2] -= DEG(35)
    sim.exec_ctrl(ql[:6], secs=0.9)
    sim.settle(0.4)
    zf = sim.cube_pos()[2]
    return dict(approach_ok=ok_arrays, touch=ncontact, z0=z0, zf=zf,
                held=bool(zf > 0.12))

rng = np.random.default_rng(2)  # (probe11:)
best = None
got = []
for dwf in [-15, 0, 15]:
    for droll in [-30, 0, 30]:
        for ddepth in [0, 0.015]:
            r = try_cfg(dwf, droll, ddepth)
            tag = f"dwf={dwf:+3d} droll={droll:+3d} dz={ddepth*1000:+.0f}mm"
            print(f"{tag}: approach_ok={r['approach_ok']} touch={r['touch']} z {r['z0']:.3f}->{r['zf']:.3f}")
            if r['held']:
                print("  ^ HOLDS")
                got.append((dwf, droll, ddepth, r))
