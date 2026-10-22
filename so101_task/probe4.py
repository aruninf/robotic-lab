"""probe4: axis-sign sanity + multi-restart IK for grasp & drop poses."""
import numpy as np
from pick_lib import Sim

DEG = np.radians
sim = Sim()
CUBE_P = np.array([0.16, 0.0])

seeds = [
    [0, 35, -55, -40, 0],
    [0, 60, -80, 30, 0],
    [0, 20, 70, 60, 0],
    [0, -30, 60, -60, 0],
    [0, 70, -40, -70, 0],
]

def try_ik(target, axis):
    best = None
    for s in seeds:
        seed = np.concatenate([DEG(s), [0.0]])
        sim.reset()
        q = sim.ik(np.asarray(target, float), seed, axis=axis, iters=400)
        score = sim.ik_pos_err + 0.1 * np.degrees(sim.ik_rot_err) / 57.3
        if best is None or score < best[0]:
            best = (score, sim.ik_pos_err, sim.ik_rot_err, q)
    return best

print("== axis sign test on grasp point (0.16, 0, 0.034) ==")
for axis in [(0, 0, -1), (0, 0, 1)]:
    score, pe, re_, q = try_ik([0.16, 0, 0.034], np.asarray(axis, float))
    print(f"axis={axis}: pos={1000*pe:6.1f} mm rot={np.degrees(re_):5.1f} deg  q={np.round(q[:5],2)}")

print("\n== best axis == across all pose targets ==")
for name, p in [
    ("hover", [0.16, 0.0, 0.10]),
    ("grasp", [0.16, 0.0, 0.034]),
    ("drop",  [0.02, 0.145, 0.12]),
]:
    score, pe, re_, q = try_ik(p, np.array([0.0, 0.0, 1.0]))
    print(f"{name:6s} pos={1000*pe:6.1f} mm rot={np.degrees(re_):5.1f} deg  q={np.round(q[:5],2)}")
