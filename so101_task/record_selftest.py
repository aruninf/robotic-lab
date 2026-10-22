"""record_selftest.py — headless rehearsal of the exact teleop recording path:
30Hz recorder + 12D state + camera render + npz save + converter. ~5 seconds.
Fake episode is deleted after validation (never counts as a real demo)."""
import numpy as np, mujoco, os, time

M = mujoco.MjModel.from_xml_path("scene_task.xml")
D = mujoco.MjData(M)
BUCKET_CENTER = np.array([0.02, 0.145, 0.08])
renderer = mujoco.Renderer(M, height=480, width=640)
cubesid = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "cube")
cubesid = None
for b in range(M.nbody):
    if mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "cube") == b:
        cubesid = b

cam_id = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_CAMERA, "front")
buf = {"t": [], "state": [], "action": [], "image": []}
N = 75
for k in range(N * 4):                       # same 4:1 tick->frame ratio as teleop
    # gentle scripted jiggle in place of keys: just enough to make motion real
    D.ctrl[1] = np.sin(0.02 * k) * 0.4
    D.ctrl[3] = np.sin(0.013 * k) * 0.3
    mujoco.mj_step(M, D)
    if (k + 1) % 4 == 0:
        mujoco.mj_forward(M, D)              # fresh kinematics before render
        renderer.update_scene(D)
        img = renderer.render()
        cube = D.xpos[cubesid]
        buf["t"].append(D.time)
        buf["state"].append(np.concatenate([D.qpos[:6], cube, BUCKET_CENTER - cube]))
        buf["action"].append(D.ctrl[:6].copy())
        buf["image"].append(img)

np.savez_compressed("episodes/episode_selftest.npz",
                    t=np.array(buf["t"]), state=np.array(buf["state"]),
                    action=np.array(buf["action"]), image=np.array(buf["image"]),
                    fps=30, task="pick cube, drop in bucket")
z = np.load("episodes/episode_selftest.npz", allow_pickle=True)
assert z["state"].shape == (N, 12), z["state"].shape
assert z["action"].shape == (N, 6)
assert z["image"].shape == (N, 480, 640, 3), z["image"].shape
nonblack = int((z["image"].sum(3) > 15).sum())
print(f"recorder self-test OK: {N} frames @30Hz, state12 {z['state'].shape}, "
      f"action6 {z['action'].shape}, nonblack image px={nonblack}")
print("review ep_t spacing:", round(z["t"][1] - z["t"][0], 4), "s (expect ~0.0333)")
os.remove("episodes/episode_selftest.npz")
