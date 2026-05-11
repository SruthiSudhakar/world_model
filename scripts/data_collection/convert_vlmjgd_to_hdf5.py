"""Convert VLMjgd (.npy + JPG frames) → ALOHA-style HDF5 episodes.

Each source episode is a dict-of-arrays `.npy` next to a `<name>_frames/`
directory of JPGs. We emit `episode_{idx:05d}.hdf5` files with the schema
the repo's `RealAlohaDataset` expects, and use `action_mode=joint` (a 7-D
passthrough already implemented in `action_utils.py`).

Output layout:
    <out_dir>/train/episode_*.hdf5
    <out_dir>/val/episode_*.hdf5

HDF5 per-episode schema:
    obs/
        images/camera_1_color   uint8  (T, H, W, 3)
        joint_pos               float32 (T, 7)   - source trajectory
        full_joint_pos          float32 (T, 7)   - same, loader only checks .shape
        world_t_robot_base      float32 (T, 1, 4, 4)  - identity (unused for ctrl_mode=joint)
    action                       float32 (T, 7)   - source trajectory
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import h5py
import numpy as np
from tqdm import tqdm

# Keep OpenCV from spawning its own thread pool — we already parallelize at the
# episode level, and nested threading just causes contention.
cv2.setNumThreads(1)


SRC_DIRS = [
    "/proj/vondrick3/datasets/VLMjgd/PnPRedLegoToBrownBowl",
    "/proj/vondrick3/datasets/VLMjgd/random",
]


def classify_episode(npy_path: str) -> str:
    """Return one of {'success', 'failure', 'random'} based on source dir + filename."""
    parent = os.path.basename(os.path.dirname(npy_path))
    if parent == "random":
        return "random"
    if os.path.basename(npy_path).startswith("failure_"):
        return "failure"
    return "success"


def find_episodes(src_dirs):
    """Returns list of (npy_path, frames_dir, label) where label is success/failure/random."""
    episodes = []
    for src in src_dirs:
        for npy in sorted(glob.glob(os.path.join(src, "*.npy"))):
            stem = Path(npy).stem
            frames_dir = os.path.join(src, f"{stem}_frames")
            if os.path.isdir(frames_dir):
                episodes.append((npy, frames_dir, classify_episode(npy)))
    return episodes


def center_crop_square(img):
    h, w = img.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    return img[top : top + side, left : left + side]


def load_frames(image_paths, frames_dir, src_dir, target_size=128):
    """Load all JPGs, center-crop to square, resize to target_size x target_size (RGB)."""
    out = np.empty((len(image_paths), target_size, target_size, 3), dtype=np.uint8)
    for i, rel_path in enumerate(image_paths):
        rel = str(rel_path)
        if os.path.isabs(rel):
            path = rel
        else:
            cand = os.path.join(frames_dir, os.path.basename(rel))
            path = cand if os.path.exists(cand) else os.path.join(src_dir, rel)
        if not os.path.exists(path):
            path = os.path.join(frames_dir, f"frame_{i:06d}.jpg")
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot read {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = center_crop_square(img)
        img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
        out[i] = img
    return out


def write_episode(out_path, frames, trajectory):
    T = trajectory.shape[0]
    traj32 = trajectory.astype(np.float32)
    # base pose: identity 4x4, one robot
    base_pose = np.tile(np.eye(4, dtype=np.float32)[None, None, :, :], (T, 1, 1, 1))

    # Atomic write: write to a temp file in the same dir, then rename. If the
    # process is interrupted mid-write, no partial episode_N.hdf5 is left
    # behind for the dataset loader to choke on.
    tmp_path = out_path + ".tmp"
    with h5py.File(tmp_path, "w") as f:
        obs = f.create_group("obs")
        obs.create_dataset("joint_pos", data=traj32, dtype=np.float32)
        obs.create_dataset("full_joint_pos", data=traj32, dtype=np.float32)
        obs.create_dataset("world_t_robot_base", data=base_pose, dtype=np.float32)
        images = obs.create_group("images")
        images.create_dataset(
            "camera_1_color",
            data=frames,
            dtype=np.uint8,
            chunks=(1, frames.shape[1], frames.shape[2], 3),
            compression="lzf",  # ~3-5x faster than gzip, decent ratio for natural images
        )
        f.create_dataset("action", data=traj32, dtype=np.float32)
    os.replace(tmp_path, out_path)


def _process_one(task):
    """Worker: load an episode and write its HDF5 file. Returns (out_path, ok, err)."""
    npy_path, frames_dir, out_path, target_size = task
    try:
        data = np.load(npy_path, allow_pickle=True).item()
        trajectory = data["trajectory"]
        image_paths = data["image_paths"]
        if trajectory.shape[0] != len(image_paths):
            T = min(trajectory.shape[0], len(image_paths))
            trajectory = trajectory[:T]
            image_paths = image_paths[:T]
        frames = load_frames(image_paths, frames_dir, os.path.dirname(npy_path), target_size)
        write_episode(out_path, frames, trajectory)
        return (out_path, True, None)
    except Exception as e:
        return (out_path, False, f"{type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True, help="Output dataset root (will contain train/ and val/).")
    p.add_argument("--target-size", type=int, default=128)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--limit", type=int, default=None, help="Only process the first N episodes (for smoke testing).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int,
                   default=min(16, (os.cpu_count() or 1)),
                   help="Episodes processed in parallel. Default = min(16, CPU count).")
    args = p.parse_args()

    episodes = find_episodes(SRC_DIRS)
    if not episodes:
        raise SystemExit(f"No episodes found in {SRC_DIRS}")
    counts = {lab: 0 for lab in ("success", "failure", "random")}
    for _, _, lab in episodes:
        counts[lab] += 1
    print(f"Found {len(episodes)} episodes total: "
          f"{counts['success']} success, {counts['failure']} failure, {counts['random']} random.")

    if args.limit is not None:
        episodes = episodes[: args.limit]

    # Stratified split: independently shuffle each class and take val_ratio
    # from each. Guarantees all classes (success / failure / random) appear
    # in both train and val in the same proportion as the full dataset.
    rng = np.random.default_rng(args.seed)
    val_idx_set = set()
    for label in ("success", "failure", "random"):
        group = [i for i, ep in enumerate(episodes) if ep[2] == label]
        if not group:
            continue
        perm = rng.permutation(len(group)).tolist()
        n_val_g = max(1, int(len(group) * args.val_ratio)) if len(group) > 1 else 0
        for k in perm[:n_val_g]:
            val_idx_set.add(group[k])
        print(f"  {label}: train={len(group) - n_val_g}, val={n_val_g}")

    train_dir = os.path.join(args.out_dir, "train")
    val_dir = os.path.join(args.out_dir, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # Assign output paths up front (deterministic given seed) so workers can
    # be fully independent — no shared counters across processes.
    tasks = []
    train_i = 0
    val_i = 0
    for i, (npy_path, frames_dir, _label) in enumerate(episodes):
        if i in val_idx_set:
            out_path = os.path.join(val_dir, f"episode_{val_i}.hdf5")
            val_i += 1
        else:
            out_path = os.path.join(train_dir, f"episode_{train_i}.hdf5")
            train_i += 1
        tasks.append((npy_path, frames_dir, out_path, args.target_size))

    print(f"Converting {len(tasks)} episodes with {args.num_workers} workers...")
    failures = []
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futures = [pool.submit(_process_one, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Converting"):
            out_path, ok, err = fut.result()
            if not ok:
                failures.append((out_path, err))

    if failures:
        print(f"\n{len(failures)} episode(s) failed:")
        for out_path, err in failures[:20]:
            print(f"  {out_path}: {err}")
    print(f"Wrote {train_i - sum(1 for p,_ in failures if '/train/' in p)} train episodes to {train_dir}")
    print(f"Wrote {val_i - sum(1 for p,_ in failures if '/val/' in p)} val episodes to {val_dir}")


if __name__ == "__main__":
    main()
