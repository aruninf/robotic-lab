"""to_lerobot.py — convert episodes/*.npz into a LeRobot v2.1 dataset directory
that is schema-compatible with the checkpoint
davidlinjiahao/lerobot_so101_base_sim_pickplace (ACT, 12D state + front camera).

Requires the NEW recorder format from teleop_pick.py:
  episode_XXXX.npz: t, state (N,12), action (N,6), image (N,480,640,3), fps, task

Output layout (mirrors lerobot_batch_001):
  meta/info.json, meta/tasks.jsonl, meta/episodes.jsonl, meta/episodes_stats.jsonl
  data/chunk-000/episode_000000.parquet
  videos/chunk-000/observation.images.front/episode_000000.mp4   (h264, 30 fps)
"""
import json, os, glob
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import imageio.v3 as iio

OUT = "lerobot_sod101_pick"
FPS = 30
CAM_KEY = "observation.images.front"
CAM_SHAPE = [480, 640, 3]
STATE_LEN = 12

VIDEO_FEATURE = {
    CAM_KEY: dict(dtype="video", shape=CAM_SHAPE,
                  names=["height", "width", "channels"],
                  info={"video.height": CAM_SHAPE[0], "video.width": CAM_SHAPE[1],
                        "video.codec": "h264", "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False, "video.fps": FPS,
                        "video.channels": 3, "has_audio": False}),
    "observation.state": dict(dtype="float32", shape=[STATE_LEN], names=None),
    "action": dict(dtype="float32", shape=[6], names=None),
    "timestamp": dict(dtype="float32", shape=[1], names=None),
    "frame_index": dict(dtype="int64", shape=[1], names=None),
    "episode_index": dict(dtype="int64", shape=[1], names=None),
    "index": dict(dtype="int64", shape=[1], names=None),
    "task_index": dict(dtype="int64", shape=[1], names=None),
}

PARQUET_SCHEMA = pa.schema([
    ("observation.state", pa.list_(pa.float32(), STATE_LEN)),
    ("action", pa.list_(pa.float32(), 6)),
    ("timestamp", pa.float32()),
    ("frame_index", pa.int64()),
    ("episode_index", pa.int64()),
    ("index", pa.int64()),
    ("task_index", pa.int64()),
])


def colstats(x):
    return dict(min=[float(v) for v in x.min(0)],
                max=[float(v) for v in x.max(0)],
                mean=[float(v) for v in x.mean(0)],
                std=[float(v) for v in x.std(0)])


def encode_mp4(frames, path, fps=FPS):
    """frames: (N,H,W,3) uint8 -> h264 mp4, yuv420p (lerobot default)."""
    import av
    container = av.open(path, mode="w")
    stream = container.add_stream("h264", rate=fps)
    stream.pix_fmt = "yuv420p"
    stream.width, stream.height = frames.shape[2], frames.shape[1]
    for f in frames:
        container.mux(stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
    container.mux(stream.encode())            # flush
    container.close()


def main(episode_dir="episodes", stats_ep_bytes=None):
    files = sorted(glob.glob(os.path.join(episode_dir, "episode_*.npz")))
    if not files:
        print("no episodes found")
        return
    for sub in ("meta", "data/chunk-000", f"videos/chunk-000/observation.images.front"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    total_frames = 0
    episodes_meta = []
    for z in files:
        pass  # two passes: count first for splits
    eps = []
    ep0 = 0
    per = []
    for ei, f in enumerate(files):
        z = np.load(f, allow_pickle=True)
        state, action = z["state"].astype(np.float32), z["action"].astype(np.float32)
        frames = z["image"]
        t = np.asarray(z["t"], np.float32)
        if min(len(state), len(action), len(t), len(frames)) < 1:
            print(f"skip short/odd episode: {f}")
            continue
        per.append((f, state, action, frames, t))

    total_episodes = len(per)
    index = 0
    for ei, (f, state, action, frames, t) in enumerate(per):
        n = len(t)
        # lerobot aligns video frames by frame_index/fps; use that as the
        # authoritative timestamp (recording sim-time can drift from the 30Hz clock)
        t = np.arange(n, dtype=np.float32) / FPS
        tbl = pa.Table.from_arrays([
            pa.array([list(map(float, s)) for s in state]),
            pa.array([list(map(float, s)) for s in action]),
            pa.array(list(t), type=pa.float32()),
            pa.array(range(n), type=pa.int64()),
            pa.array([ei] * n, type=pa.int64()),
            pa.array(range(index, index + n), type=pa.int64()),
            pa.array([0] * n, type=pa.int64()),
        ], schema=PARQUET_SCHEMA)
        pq.write_table(tbl, os.path.join(OUT, "data/chunk-000", f"episode_{ei:06d}.parquet"))
        encode_mp4(frames, os.path.join(OUT, "videos/chunk-000/observation.images.front",
                                        f"episode_{ei:06d}.mp4"))
        total_frames += n
        index += n
        episodes_meta.append({"episode_index": ei, "tasks": [0], "length": n})

    info = dict(codebase_version="v2.1", robot_type="so101",
                total_episodes=total_episodes, total_frames=total_frames,
                total_tasks=1, total_videos=total_episodes, total_chunks=1,
                chunks_size=1000, fps=FPS,
                splits={"train": f"0:{total_episodes}"},
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                features=VIDEO_FEATURE)
    with open(os.path.join(OUT, "meta/info.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    with open(os.path.join(OUT, "meta/tasks.jsonl"), "w") as fh:
        fh.write(json.dumps({"task_index": 0, "task": 0}) + "\n")
    with open(os.path.join(OUT, "meta/episodes.jsonl"), "w") as fh:
        for e in episodes_meta:
            fh.write(json.dumps(e) + "\n")
    # per-episode stats (v2.1 expects episodes_stats.jsonl)
    with open(os.path.join(OUT, "meta/episodes_stats.jsonl"), "w") as fh:
        for ei, (f, state, action, frames, t) in enumerate(per):
            fh.write(json.dumps({"episode_index": ei, "stats": {
                "observation.state": colstats(state),
                "action": colstats(action),
                "timestamp": colstats(t[:, None]),
            }}) + "\n")
    print(f"wrote {OUT}: {total_episodes} episodes, {total_frames} frames")


if __name__ == "__main__":
    main()
