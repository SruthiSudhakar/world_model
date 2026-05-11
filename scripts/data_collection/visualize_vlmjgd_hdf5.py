"""Render each converted HDF5 episode as an MP4 for quick inspection.

Default: writes one mp4 per episode to <hdf5_dir>/videos/.
Optionally overlays the per-frame action and joint_pos values.

Usage:
python scripts/data_collection/visualize_vlmjgd_hdf5.py \
 --dataset-dir data/vlmjgd \
 --split val \
 --limit 5 \
 --overlay-action
"""

import argparse
import glob
import os

import cv2
import h5py
import numpy as np
from tqdm import tqdm


def render_episode(h5_path: str, out_path: str, fps: int, overlay_action: bool, scale: int) -> None:
    with h5py.File(h5_path, "r") as f:
        frames = f["obs"]["images"]["camera_1_color"][()]  # (T, H, W, 3) uint8 RGB
        action = f["action"][()] if "action" in f else None
        joint_pos = f["obs"]["joint_pos"][()] if "joint_pos" in f["obs"] else None

    T, H, W, _ = frames.shape
    out_h, out_w = H * scale, W * scale
    panel_w = 360 if overlay_action else 0
    canvas_w = out_w + panel_w

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (canvas_w, out_h))

    for t in range(T):
        # RGB -> BGR for cv2 + upscale
        bgr = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
        if scale != 1:
            bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_NEAREST)

        # Step counter in top-left
        cv2.putText(bgr, f"t={t}/{T-1}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2, cv2.LINE_AA)

        if overlay_action:
            panel = np.zeros((out_h, panel_w, 3), dtype=np.uint8)
            y = 20
            cv2.putText(panel, os.path.basename(h5_path), (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
            y += 28
            if action is not None:
                cv2.putText(panel, "action (T,7):", (8, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
                y += 22
                for d in range(action.shape[1]):
                    cv2.putText(panel, f"  [{d}] {action[t, d]:+.4f}", (8, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    y += 18
                y += 6
            if joint_pos is not None:
                cv2.putText(panel, "joint_pos (T,7):", (8, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1, cv2.LINE_AA)
                y += 22
                for d in range(joint_pos.shape[1]):
                    cv2.putText(panel, f"  [{d}] {joint_pos[t, d]:+.4f}", (8, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
                    y += 18
            frame = np.concatenate([bgr, panel], axis=1)
        else:
            frame = bgr

        writer.write(frame)

    writer.release()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True,
                   help="Root containing train/ and val/ subdirs of HDF5 episodes.")
    p.add_argument("--split", choices=["train", "val", "both"], default="train")
    p.add_argument("--out-dir", default=None,
                   help="Where to write MP4s. Default: <dataset-dir>/videos/<split>/")
    p.add_argument("--limit", type=int, default=None, help="Only render the first N episodes per split.")
    p.add_argument("--fps", type=int, default=30, help="Output video frame rate.")
    p.add_argument("--scale", type=int, default=2,
                   help="Upscale factor for the image panel (default 2 -> 256x256).")
    p.add_argument("--overlay-action", action="store_true",
                   help="Add a side panel showing per-step action and joint_pos values.")
    args = p.parse_args()

    splits = ["train", "val"] if args.split == "both" else [args.split]
    base_out = args.out_dir or os.path.join(args.dataset_dir, "videos")

    for split in splits:
        ep_paths = sorted(glob.glob(os.path.join(args.dataset_dir, split, "episode_*.hdf5")))
        if not ep_paths:
            print(f"[skip] No episodes in {args.dataset_dir}/{split}/")
            continue
        if args.limit is not None:
            ep_paths = ep_paths[: args.limit]
        out_dir = os.path.join(base_out, split)
        os.makedirs(out_dir, exist_ok=True)
        print(f"Rendering {len(ep_paths)} episodes from {split} -> {out_dir}")
        for h5_path in tqdm(ep_paths, desc=split):
            stem = os.path.splitext(os.path.basename(h5_path))[0]
            out_path = os.path.join(out_dir, f"{stem}.mp4")
            render_episode(h5_path, out_path, args.fps, args.overlay_action, args.scale)


if __name__ == "__main__":
    main()
