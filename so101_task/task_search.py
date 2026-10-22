"""task_search.py: find a working pick-and-drop, end to end, then print the recipe.
Grid search over grip geometry in PHYSICS space (no IK assumptions), then, on
hold success, execute transport over the bucket and a final drop (exec_status)."""
import numpy as np, mujoco, json
from pick_lib import Sim

DEG = np.radians
sim = Sim()
m, d = sim.m, sim.d
UP = np.array([0.0, 0.0, 1.0])
lo, hi = sim.jnt_range[:, 0], sim.jnt_range[:, 1]
GRASP = np.array([0.16, 0.0, 0.085])
REST = np.concatenate([DEG([0, 35, -55, -40, 0]), [0.0]])
BUCKET = np.array([0.02, 0.145, 0.08])     # bucket base on tabletop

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

BASE, _ = cem(GRASP, gens=12, seed=1)
print("base q:", np.round(BASE, 3), flush=True)

def full_attempt(dwf, droll, ddx, ddepth, latin=False):
    q5 = BASE + np.array([0.0, DEG(0), DEG(0), DEG(dwf), DEG(droll)])
    tgt = np.array([0.16 + ddx, 0.0, 0.085 + ddepth])
    # micro-CEM to keep the site on target after perturb
    rng = np.random.default_rng(7)
    mu, sd = q5.copy(), np.full(5, DEG(6))
    for _ in range(5):
        X = np.clip(rng.normal(mu, sd, size=(120, 5)), lo, hi)
        F = np.array([kin(x, tgt) for x in X])
        idx = np.argsort(F)[:20]
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
    q = X[idx[0]]
    sim.reset(ctrl=REST)
    sim.set_cube(pos=[0.16, 0.0, 0.085])
    sim.exec_ctrl(np.append(q, 0.0), secs=0.7)
    sim.settle(0.2)
    if np.linalg.norm(sim.cube_pos()[:2] - [0.16, 0]) > 0.012:
        return None
    sim.exec_ctrl(np.append(q, 1.75), secs=0.4)
    sim.settle(0.3)
    z0 = sim.cube_pos()[2]
    ql = np.append(q, 1.75); ql[1] += DEG(30); ql[2] -= DEG(30)
    sim.exec_ctrl(ql[:6], secs=0.8)
    sim.settle(0.4)
    zf = sim.cube_pos()[2]
    return dict(q=q, z0=z0, zf=zf, held=bool(zf > 0.10), ddepth=ddepth)

print("== grip search...", flush=True)
winner = None
for droll in [-60, -40, -20, 0, 20, 40, 60]:
    for dwf in [-10, 0, 10]:
        for (ddx, ddepth) in [(0.0, -0.008), (0.0, 0.0), (0.006, 0.0), (0.0, 0.012)]:
            r = full_attempt(dwf, droll, ddx, ddepth)
            tag = f"roll={droll:+3d} wf={dwf:+3d} dx={ddx*1000:+.1f} dz={ddepth*1000:+.1f}"
            if r is None:
                print(tag, "-> cube displaced, skip", flush=True)
                continue
            print(f"{tag}: touch={sim.count_gripper_touch()} z {r['z0']:.3f}->{r['zf']:.3f} held={r['held']}", flush=True)
            if r["held"] and winner is None:
                winner = (dwf, droll, ddx, ddepth, r)
                print("  ^ WINNER — saving grip", flush=True)
                break
        if winner: break
    if winner: break

if winner is None:
    print("NO grip found in grid", flush=True)
    raise SystemExit(0)

dwf, droll, ddx, ddepth, r = winner
print("\n== transport + drop with found grip ==", flush=True)
# re-run the grip for a clean start, then lift, move over bucket, release
sim.reset(ctrl=REST)
sim.set_cube(pos=[0.16, 0.0, 0.085])
tgt = np.array([0.16 + ddx, 0.0, 0.085 + ddepth])
rng = np.random.default_rng(7)
q5 = BASE + np.array([0.0, 0.0, 0.0, DEG(dwf), DEG(droll)])
mu, sd = q5.copy(), np.full(5, DEG(6))
for _ in range(5):
    X = np.clip(rng.normal(mu, sd, size=(120, 5)), lo, hi)
    F = np.array([kin(x, tgt) for x in X])
    idx = np.argsort(F)[:20]
    mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
q = X[idx[0]]
sim.exec_ctrl(np.append(q, 0.0), secs=0.7); sim.settle(0.2)
sim.exec_ctrl(np.append(q, 1.75), secs=0.4); sim.settle(0.3)
desc_q = sim.d.ctrl[:6].copy()
print("grip q:", np.round(desc_q, 3), flush=True)

# lift to a hover high above the table while holding, then swing over bucket
hover_q = desc_q.copy()
hover_q[1] += DEG(40); hover_q[2] -= DEG(40)
sim.exec_ctrl(hover_q, secs=1.0); sim.settle(0.4)
z_lifted = sim.cube_pos()[2]
print("lifted cube z:", round(z_lifted, 3), flush=True)
# swing: solve IK over-bucket matching the SAME orientation family as the grip
gx = desc_q[:5]
grip_axis = None
mujoco.mj_forward(m, d)   # (grip config is no longer shown; approximate with roll hold)
roll_keep = desc_q[4]
mu, sd = hover_q[:5].copy(), np.full(5, DEG(8))
drop_t = np.array([BUCKET[0], BUCKET[1], 0.16])
for _ in range(8):
    X = np.clip(rng.normal(mu, sd, size=(200, 5)), lo, hi)
    def f(x):
        d.qpos[:5] = x
        mujoco.mj_forward(m, d)
        return float(np.linalg.norm(drop_t - d.site_xpos[sim.sid]) + 0.5 * abs(x[4] - roll_keep))
    F = np.array([f(x) for x in X])
    idx = np.argsort(F)[:20]
    mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-3
q_sw = X[idx[0]]
for frac in np.linspace(0.25, 1.0, 4):
    mid = hover_q[:5] + (q_sw - hover_q[:5]) * frac
    sim.exec_ctrl(np.append(mid, 1.75), secs=0.5)
sim.settle(0.3)
over_cube = sim.cube_pos()
print("over-bucket cube pos:", np.round(over_cube, 3), flush=True)
# release
sim.exec_ctrl(np.append(sim.d.ctrl[:5], -0.17), secs=0.4)
sim.settle(1.2)
final = sim.cube_pos()
dist, z = sim.drop_error(BUCKET)
print(f"FINAL: cube {np.round(final,3)}  dist_to_bucket_xy={dist*1000:.1f} mm  z={z:.4f}  "
      f"DROPPED={'YES' if dist<0.035 else 'no'}", flush=True)
