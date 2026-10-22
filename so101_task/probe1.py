"""probe1: can the arm reach the cube & bucket? where is the gripper axis pointing?
No gripping yet — pure kinematics checks, prints compact facts."""
import numpy as np, mujoco
from pick_lib import Sim, DOWN

sim = Sim()
sim.set_state(np.zeros(12))          # all joints at 0
sim.settle(0.5)

print("== home pose ==")
print("site pos   :", np.round(sim.site_pos(), 4))
print("site z-axis:", np.round(sim.site_axis(), 3), " (approach direction)")
print("cube pos   :", np.round(sim.cube_pos(), 4))

for name, tgt in [
    ("hover-above-cube", np.array([0.16, 0.00, 0.10])),
    ("cube-grasp-depth", np.array([0.16, 0.00, 0.030])),
    ("over-bucket-drop", np.array([0.02, 0.145, 0.11])),
]:
    e = sim.move_to(tgt, secs=1.0, max_ticks=300)
    settled = sim.site_pos()
    print(f"\n== move_to {name} ==")
    print("target     :", np.round(tgt, 4))
    print("final site :", np.round(settled, 4), " pos err %.1f mm" % (1000.0 * e))
    print("z-axis     :", np.round(sim.site_axis(), 3))
    mujoco.mj_forward(sim.m, sim.d)
    print("axis-gap vs down: %.1f deg" % np.degrees(np.arccos(np.clip(np.dot(sim.site_axis(), DOWN), -1, 1))))
    # gravity sag check
    q_now = sim.d.ctrl[:6].copy()
    sim.settle(0.3)
    print("sag err    : %.1f mm" % (1000.0 * np.linalg.norm(sim.site_pos() - settled)))

sim.set_state(np.zeros(12)); sim.settle(0.3)
print("\n== gripper sweep (jaw/ctrl direction probe) ==")
for ctrl in [-0.17, 0.0, 0.4, 0.8, 1.2, 1.6, 1.745]:
    sim.d.ctrl[5] = ctrl
    sim.settle(0.4)
    print(f"ctrl={ctrl:6.2f} -> cube contacts: {len(sim.cube_contacts())}, parts={sorted(sim.contact_parts())}")
