"""probe2: offline-IK reachability for hover / grasp / drop targets, axis=down."""
import numpy as np
from pick_lib import Sim, DOWN

DEG = np.radians
sim = Sim()

SEED = np.concatenate([[0.0, DEG(35), DEG(-55), DEG(-40), 0.0], [0.0]])

tests = [
    ("hover-above-cube", [0.16, 0.00, 0.100]),
    ("grasp-at-cube",    [0.16, 0.00, 0.034]),
    ("over-bucket-drop", [0.02, 0.145, 0.120]),
]
for name, p in tests:
    sim.reset()
    q = sim.ik(np.asarray(p, float), SEED, axis=DOWN)
    print(f"{name:18s} target={np.round(p,3)}  pos_err={1e3*sim.ik_pos_err:6.1f} mm"
          f"  rot_err={np.degrees(sim.ik_rot_err):5.1f} deg  q={np.round(q[:5],2)}")
