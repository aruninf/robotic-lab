"""probe5: global search (DE) for a legal 5-joint IK at the grasp & drop points."""
import numpy as np
from scipy.optimize import differential_evolution
import mujoco
from pick_lib import Sim, DOWN, _axis_err

DEG = np.radians
sim = Sim()
m, d = sim.m, sim.d
lo, hi = sim.jnt_range[:, 0], sim.jnt_range[:, 1]
site_zaxis = sim.site_zaxis

def kin_err(q5, target, axes):
    d.qpos[:5] = q5
    mujoco.mj_forward(m, d)
    e_pos = np.linalg.norm(target - d.site_xpos[sim.sid])
    ax = site_zaxis(d, sim.sid)
    e_rot = min(np.linalg.norm(_axis_err(ax, a)) for a in axes)
    return e_pos + 0.15 * e_rot

def solve(target, axes, tag):
    f = lambda q5: kin_err(q5, target, axes)
    r = differential_evolution(f, list(zip(lo, hi)), seed=1, maxiter=400,
                               popsize=25, tol=1e-8, polish=True)
    d.qpos[:5] = r.x
    mujoco.mj_forward(m, d)
    print(f"{tag:18s} pos={1000*r.fun/1:6.1f} mm-ish  err_terms->"
          f" pos={1000*np.linalg.norm(target-d.site_xpos[sim.sid]):5.1f} mm"
          f" rot={np.degrees(min(np.linalg.norm(_axis_err(site_zaxis(d,sim.sid),a)) for a in axes)):4.0f} deg"
          f"  q={np.round(r.x,2)}")
    return r.x

print("== DE-IK on grasp point, axis candidates: fingers-down or fingers-up ==")
GRASP = np.array([0.16, 0.0, 0.034])
UP, DN = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
qg = solve(GRASP, [UP, DN], "grasp (0.16,0,.034)")
solve(np.array([0.16, 0.0, 0.10]), [UP, DN], "hover (0.16,0,.10)")
solve(np.array([0.02, 0.145, 0.12]), [UP, DN], "drop (0.02,.145,.12)")
