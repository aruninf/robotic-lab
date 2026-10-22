# SO-101 pick -> bucket (sim mini-lab, mirrors the pretrained checkpoint schema)

Task scene: SO-101 arm, work table, red cube, blue bucket. Same family as
lerobot/so101-tabletop-mujoco (EnvHub).

## Collect demos (you teleoperate)
    ../.venv/bin/mjpython teleop_pick.py
Keys: w/s lift · a/d pan · q/e elbow · z/x wrist · c/v roll · SPACE grip
      t record start/stop · r reset · ESC quit (auto-save)
Saves episodes/episode_XXXX.npz at 30 Hz with:
  state (12): 6 joints + cube position(3) + cube-to-bin vector(3)
  action (6), image (480x640 RGB from "front" camera)   <- matches
  davidlinjiahao/lerobot_so101_base_sim_pickplace exactly.

## Convert to a LeRobot v2.1 dataset
    ../.venv/bin/python to_lerobot.py
Writes lerobot_sod101_pick/ with layout identical to
davidlinjiahao/lerobot_batch_001 (the source dataset of the pretrained ACT).
Trainable/fine-tunable inside lerobot 0.6.x (needs torch>=2.7: run in
linux docker CPU, then real training on Colab/RunPod GPU).

## Diagnostics history
probe1..13.py + task_search.py: why scripted IK grip doesn't work on this arm
(45-degree tool cone, wrist +-95 deg limits) - the reason ACT/imitation
is the right tool.
