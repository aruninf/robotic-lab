"""teleop_pick.py — drive the SO-101 with the keyboard in its own window.
No Accessibility permission needed: keys are read from the sim window itself
(GLFW callbacks), not globally — pynput is not used (crashes on macOS 26).

Recording matches the pretrained checkpoint davidlinjiahao/lerobot_so101_base
_sim_pickplace schema: observation.state (12) = 6 joints + cube pos (3) +
cube-to-bin vector (3); observation.images.front (480x640 RGB); action (6); 30 Hz.

Run:   ../.venv/bin/mjpython teleop_pick.py     (from ~/robot-lab/so101_task)

Controls (window must have focus):
  w/s shoulder_lift   a/d pan   q/e elbow   z/x wrist_flex   c/v roll
  SPACE gripper (hold close, release open)  r reset  t record start/stop
  left-drag orbit camera, scroll zoom, ESC quit
"""
import numpy as np
import sys, os, time
import mujoco
from mujoco.glfw import glfw

M = mujoco.MjModel.from_xml_path("scene_task.xml")
D = mujoco.MjData(M)
EPISODE_DIR = "episodes"
os.makedirs(EPISODE_DIR, exist_ok=True)

DEG = np.radians
BINDS = {                                   # glfw key -> (ctrl idx, deg/frame)
    glfw.KEY_A: (0, +1.2), glfw.KEY_D: (0, -1.2),   # shoulder_pan
    glfw.KEY_W: (1, +1.0), glfw.KEY_S: (1, -1.0),   # shoulder_lift
    glfw.KEY_Q: (2, +1.2), glfw.KEY_E: (2, -1.2),   # elbow_flex
    glfw.KEY_Z: (3, +1.5), glfw.KEY_X: (3, -1.5),   # wrist_flex
    glfw.KEY_C: (4, +2.0), glfw.KEY_V: (4, -2.0),   # wrist_roll
}
OPEN_V, CLOSE_V = 1.745, -0.145      # jaw kinematics: -0.175 = jaw meets fixed jaw (closed); +1.745 = fully open
WS_MIN = np.array([0.03, -0.10, 0.02])      # sim workspace the hand steers inside
WS_MAX = np.array([0.28,  0.20, 0.32])
CAM_H, CAM_W = 480, 640
REC_HZ = 30
BUCKET_CENTER = np.array([0.10, 0.20, 0.08])
CUBE_BODY = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "cube")
GRIP_BODY = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "gripper")
SITE_ID = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
EQ_ID = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_EQUALITY, "sticky_grip")

def stick_weld():
    """weld the cube so its center rides exactly at the gripper site (claw plane):
    no sideways ride-offset while pan swings, and site-over-bucket = cube-over-bucket.
    shortcut: welded ride ignores jaw clearance; upgrading needs corrected jaw meshes."""
    conj = np.zeros(4); mujoco.mju_negQuat(conj, D.xquat[GRIP_BODY])
    # NOTE (verified on 3.10): weld's [0:3] slot = body1-in-body2 translation;
    # the [3:6] slot is an anchor offset and mutates the pose when used for this
    p_local = np.zeros(3); mujoco.mju_rotVecQuat(p_local, D.site_xpos[SITE_ID] - D.xpos[GRIP_BODY], conj)
    q_rel = np.zeros(4); mujoco.mju_mulQuat(q_rel, conj, D.xquat[CUBE_BODY])
    M.eq_data[EQ_ID][:] = 0.0
    M.eq_data[EQ_ID][0:3] = p_local
    M.eq_data[EQ_ID][6:10] = q_rel
    D.eq_active[EQ_ID] = True             # NOTE: 3.10 runtime state lives on data

pressed = set()
recording = False
rec_count = 0
last_key = "-"
buf = {"t": [], "state": [], "action": [], "image": []}
renderer = None
last_rec = 0.0

def next_episode_id():
    n = len([f for f in os.listdir(EPISODE_DIR) if f.endswith(".npz")])
    return f"{n:04d}"

def save_episode():
    global buf, ep_t, rec_count
    if len(buf["t"]) < 30:
        if recording:
            print("episode too short, not saved")
            return False
    else:
        eid = next_episode_id()
        np.savez_compressed(
            os.path.join(EPISODE_DIR, f"episode_{eid}.npz"),
            t=np.array(buf["t"]),
            state=np.array(buf["state"]),
            action=np.array(buf["action"]),
            image=np.array(buf["image"]),
            fps=REC_HZ,
            task="pick cube, drop in bucket",
        )
        print(f"\nsaved episode_{eid}.npz  ({len(buf['t'])} frames @ {REC_HZ} Hz)\n", flush=True)
    buf = {"t": [], "state": [], "action": [], "image": []}   # always reset (short ones too)

def on_press(key):
    global recording, renderer, ep_t, rec_count
    if key == "t":
        if recording:
            recording = False
            save_episode()
        else:
            recording = True
            if renderer is None:
                renderer = mujoco.Renderer(M, height=CAM_H, width=CAM_W)
            print("recording...", flush=True)

def reset_arm():
    D.ctrl[:6] = 0
    D.qpos[:6] = 0
    D.qpos[6:9] = [0.16, 0.0, 0.166]     # cube on its pedestal
    D.qpos[9:13] = [1, 0, 0, 0]
    D.qvel[:] = 0
    if EQ_ID >= 0:
        D.eq_active[EQ_ID] = False
    mujoco.mj_forward(M, D)

def clamp(i):
    return np.clip(D.ctrl[i], *M.actuator_ctrlrange[i])

def tick():
    for i_key, (i, dps) in BINDS.items():
        if i_key in pressed:
            D.ctrl[i] = np.clip(D.ctrl[i] + DEG(dps), *M.actuator_ctrlrange[i])
    # gripper: sweep toward open/close at 30 deg per tick
    tgt = CLOSE_V if glfw.KEY_SPACE in pressed else OPEN_V
    step = DEG(30) * np.sign(tgt - D.ctrl[5])
    if abs(tgt - D.ctrl[5]) <= step:
        D.ctrl[5] = tgt
    else:
        D.ctrl[5] = np.clip(D.ctrl[5] + step, *M.actuator_ctrlrange[5])
    # sticky grip: weld cube when commanded closed & near it; weld off on open
    near = np.linalg.norm(D.site_xpos[SITE_ID] - D.xpos[CUBE_BODY]) < 0.055
    if EQ_ID >= 0:
        if near and D.ctrl[5] < 0.0 and not D.eq_active[EQ_ID]:
            stick_weld()
        elif D.ctrl[5] > 0.3:
            D.eq_active[EQ_ID] = False
    mujoco.mj_step(M, D)
    mujoco.mj_step(M, D)
    ep_t = D.time

def record_frame():
    global ep_t
    mujoco.mj_forward(M, D)      # fresh kinematics before render
    renderer.update_scene(D, camera=CAM_ID)
    img = renderer.render()
    cube = D.xpos[CUBE_BODY].copy()
    buf["t"].append(D.time)
    buf["state"].append(np.concatenate([D.qpos[:6], cube, BUCKET_CENTER - cube]))
    buf["action"].append(D.ctrl[:6].copy())
    buf["image"].append(img)

ep_t = 0.0
CAM_ID = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_CAMERA, "front")

# ---------------- gesture teleop (MediaPipe webcam hands) ----------------
class HandCursor:
    """webcam hand -> smoothed 3D sim target + pinch (thumb-index). Keyboard still works."""
    def __init__(self):
        import cv2, mediapipe as mp
        self._cv2, self._mp = cv2, mp
        self.cap = cv2.VideoCapture(0)
        self.hands = mp.solutions.hands.Hands(max_num_hands=1,
                                              min_detection_confidence=0.6,
                                              min_tracking_confidence=0.5)
        self.tgt = np.array([0.16, 0.0, 0.20])   # starts above the cube
        self.pin = False
        self.bad = 0
        self.tracked = False

    def update(self):
        cv2 = self._cv2
        ok, frame = self.cap.read()
        if not ok:
            self.bad += 1
            if self.bad == 15:
                print("\nno webcam frames — grant camera access: System Settings → "
                      "Privacy & Security → Camera → allow your terminal, then restart\n")
            return self.tgt, self.pin, False
        self.bad = 0
        frame = cv2.flip(frame, 1)
        res = self.hands.process(frame[..., ::-1])
        self.tracked = bool(res.multi_hand_landmarks)
        if self.tracked:
            lm = res.multi_hand_landmarks[0].landmark
            palm = max(float(np.hypot(lm[5].x - lm[0].x, lm[5].y - lm[0].y)), 1e-6)  # depth proxy
            ratio = float(np.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)) / palm
            if ratio < 0.30: self.pin = True
            elif ratio > 0.40: self.pin = False
            # image axes -> sim axes: x right, y top->up, palm size -> forward reach
            raw = np.array([
                WS_MIN[0] + (WS_MAX[0] - WS_MIN[0]) * lm[5].x,
                WS_MAX[1] + (WS_MIN[1] - WS_MAX[1]) * float(np.clip((palm - 0.10) / 0.22, 0, 1)),
                WS_MAX[2] + (WS_MIN[2] - WS_MAX[2]) * lm[5].y,
            ])
            self.tgt = self.tgt + 0.35 * (raw - self.tgt)      # low-pass, kills jitter
            for pt in (4, 5, 8, 0):
                cv2.circle(frame, (int(lm[pt].x * frame.shape[1]), int(lm[pt].y * frame.shape[0])), 4, (0, 255, 255), -1)
            cv2.putText(frame, f"pinch={'CLOSE' if self.pin else 'open'} ({ratio:.2f})",
                        (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "no hand — keyboard fallback active", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 128, 255), 2)
        small = cv2.resize(frame, (frame.shape[1] // 3, frame.shape[0] // 3))
        cv2.imshow("hand control", small)
        cv2.waitKey(1)
        return self.tgt, self.pin, self.tracked

    def close(self):
        self.cap.release()
        self._cv2.destroyAllWindows()

def gesture_step(gest, ik_sim):
    """hand -> IK target -> rate-limited servo ctrl; pinch drives gripper."""
    tgt, pinch, tracked = gest.update()
    if not tracked:
        return
    q = ik_sim.ik(tgt, D.qpos[:6].copy(), axis=None, iters=50)   # position-only: wrist cone is too tight for axis=DOWN
    for j in range(5):
        D.ctrl[j] = float(np.clip(q[j], D.ctrl[j] - 0.07, D.ctrl[j] + 0.07))
    # pinch overrides SPACE for the gripper
    step = DEG(30) * np.sign((CLOSE_V if pinch else OPEN_V) - D.ctrl[5])
    new = D.ctrl[5] + step
    D.ctrl[5] = float(min(new, CLOSE_V)) if step > 0 else float(max(new, OPEN_V))

def key_cb(window, key, scancode, action, mods):
    global pressed, last_key
    if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
        glfw.set_window_should_close(window, 1)
        return
    if action in (glfw.PRESS, glfw.REPEAT):
        if key not in pressed:                      # first press only: proof keys arrive
            print(f"key {chr(key) if 32 <= key < 127 else key} down", flush=True)
            last_key = chr(key) if 32 <= key < 127 else "?"
        pressed.add(key)
        if key == glfw.KEY_T and action == glfw.PRESS:
            on_press("t")
    elif action == glfw.RELEASE:
        pressed.discard(key)

def main():
    global ep_t, recording, last_rec
    use_gestures = "--gestures" in sys.argv
    gest = None
    ik_sim = None
    if use_gestures:
        import pick_lib
        gest = HandCursor()
        ik_sim = pick_lib.Sim()      # own model/data, used only for IK math
    if not glfw.init():
        raise SystemExit("glfw init failed")
    glfw.window_hint(glfw.SAMPLES, 4)
    w, h = 1280, 800
    window = glfw.create_window(w, h, "SO-101 teleop — keys control the arm", None, None)
    if not window:
        glfw.terminate()
        raise SystemExit("window failed")
    glfw.make_context_current(window)
    glfw.set_key_callback(window, key_cb)
    glfw.swap_interval(1)
    # macOS: background-launched processes don't get key focus unless activated
    try:
        from AppKit import NSApplication, NSApplicationActivationPolicyRegular
        app = NSApplication.sharedApplication()
        app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
        app.activateIgnoringOtherApps_(True)
    except ImportError:
        pass                       # headless/tests: no window server
    glfw.show_window(window)
    glfw.focus_window(window)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.14, 0.02, 0.10]
    cam.distance = 0.85
    cam.azimuth = 130.0
    cam.elevation = -22.0
    opt = mujoco.MjvOption()
    scene = mujoco.MjvScene(M, maxgeom=20000)
    ctx = mujoco.MjrContext(M, mujoco.mjtFontScale.mjFONTSCALE_150)
    viewport = mujoco.MjrRect(0, 0, w, h)

    def framebuffer_cb(window, fw, fh):
        nonlocal viewport
        viewport.width, viewport.height = fw, fh
    glfw.set_framebuffer_size_callback(window, framebuffer_cb)

    reset_arm()
    print("\nTeleop live. w/s lift · a/d pan · q/e elbow · z/x wrist · c/v roll · SPACE grip · t record · r reset · ESC quit")
    print("Goal: sweep the cube up from the table, carry it over the blue bucket, release.\n")

    auto = [float(x) for x in os.environ.get("TELEOP_AUTO_RECORD", "").split(",") if x]
    t0 = time.time()
    while not glfw.window_should_close(window):
        # physics + record
        tick()
        if gest is not None:
            gesture_step(gest, ik_sim)
        now = time.time()
        if auto and time.time() - t0 >= auto[0]:
            auto.pop(0)
            on_press("t")
        if auto and time.time() - t0 >= auto[0]:
            auto.pop(0)
            on_press("t")
        if recording and now - last_rec >= 1.0 / REC_HZ:
            last_rec = now
            record_frame()
        if glfw.KEY_R in pressed:
            pressed.discard(glfw.KEY_R)
            reset_arm()
        # render
        mujoco.mjv_updateScene(M, D, opt, mujoco.MjvPerturb(), cam,
                               mujoco.mjtCatBit.mjCAT_ALL, scene)
        mujoco.mjr_overlay(mujoco.mjtFontScale.mjFONTSCALE_150,
                           mujoco.mjtGridPos.mjGRID_TOPLEFT, viewport,
                           f"rec={recording}  last key: {last_key}  SPACE=grip  r=reset  ESC=quit",
                           ("hand: pinch=grip  " if gest is not None else "") +
                           "w/s lift  a/d pan  q/e elbow  z/x wrist  c/v roll  t=record",
                           ctx)
        mujoco.mjr_render(viewport, scene, ctx)
        glfw.swap_buffers(window)
        glfw.poll_events()
        # pace ~120Hz physics interaction
        time.sleep(max(0.0, 1.0 / 120 - (time.time() - now)))

    if len(buf["t"]) > 30:
        save_episode()
    glfw.terminate()
    if gest is not None:
        gest.close()
    print("bye.")

if __name__ == "__main__":
    main()
