"""probe3: with joint limits, sweep approach tilt x grasp depth for the cube."""
import numpy as np
from pick_lib import Sim

DEG = np.radians
sim = Sim()
CUBE = np.array([0.16, 0.0])

for tilt_deg in [0, 20, 35, 50]:
    tilt = DEG(-tilt_deg)              # approach leans TOWARD base? try both signs below
    for sign in (+1.0, -1.0):
        axis = np.array([sign * np.sin(DEG(tilt_deg)), 0.0, -np.cos(DEG(tilt_deg))])
        for depth in [0.055, 0.045, 0.038, 0.032]:
            tgt = np.array([CUBE[0], CUBE[1], depth])
            sim.reset()
            seed = np.concatenate([[0.0, DEG(35), DEG(-55), DEG(-40), 0.0], [0.0]])
            sim.ik(tgt, seed, axis=axis)
            print(f"tilt={tilt_deg:2d} sign={sign:+.0f} depth={depth:.3f} ->"
                  f" pos={1000*sim.ik_pos_err:5.1f}mm rot={np.degrees(sim.ik_rot_err):4.0f}deg"
                  f" q={np.round(sim.d.qpos[0,],2) if False else np.round(sim.d.qpos[:5],2)}")
