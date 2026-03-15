"""
Compare smoothness metrics between checkpoints using evaluate_flow_matching pipeline.

Usage:
    python -m src.sparse2dense.scripts.compare_checkpoint_smoothness \
        checkpoint_a=checkpoints/v5_from_v6_boundary/best_model.pt \
        checkpoint_b=checkpoints/v5_accjerk/best_model.pt \
        data_path=src/sparse2dense/motion/20260210livingroom_forlab \
        clip_count=20 frame_offset=50 max_chunks=20 \
        inference_mode=overlap_blend inference_stride=5 inference_blend=cosine \
        save_csv=visualizations/smoothness_compare.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.sparse2dense.scripts.evaluate_flow_matching import (
    FlowMatchingMLP,
    MotionLoader,
    HISTORY_LEN,
    FUTURE_LEN,
    prepare_chunk_playback_data,
    compute_chunk_jitter_metrics,
)


def parse_args() -> Dict[str, str]:
    args: Dict[str, str] = {}
    for raw in sys.argv[1:]:
        if "=" in raw:
            k, v = raw.split("=", 1)
            args[k] = v
    return args


def aggregate(rows: List[dict], key: str) -> tuple[float, float]:
    values = [float(r[key]) for r in rows]
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


def main():
    args = parse_args()

    checkpoint_a = args.get("checkpoint_a", "checkpoints/v5_from_v6_boundary/best_model.pt")
    checkpoint_b = args.get("checkpoint_b", "checkpoints/v5_accjerk/best_model.pt")
    data_path = args.get("data_path", "src/sparse2dense/motion/20260210livingroom_forlab")

    clip_count = int(args.get("clip_count", "20"))
    frame_offset = int(args.get("frame_offset", "50"))
    max_chunks = int(args.get("max_chunks", "20"))
    inference_batch_size = int(args.get("inference_batch_size", "64"))

    inference_mode = args.get("inference_mode", "overlap_blend")
    inference_stride = int(args.get("inference_stride", "5"))
    inference_blend = args.get("inference_blend", "cosine")

    save_csv = args.get("save_csv", "")
    device = args.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    checkpoints = [
        ("A", checkpoint_a),
        ("B", checkpoint_b),
    ]

    print("=" * 80)
    print("Checkpoint smoothness comparison")
    print("=" * 80)
    print(f"device={device}")
    print(f"data_path={data_path}")
    print(f"clip_count={clip_count}, frame_offset={frame_offset}, max_chunks={max_chunks}")
    print(
        f"inference_mode={inference_mode}, stride={inference_stride}, "
        f"blend={inference_blend}, batch_size={inference_batch_size}"
    )

    loader = MotionLoader(data_path, device="cpu")
    num_clips = len(loader.clip_id_head)
    clip_ids = np.linspace(0, num_clips - 1, clip_count, dtype=int)

    nd = np.load(f"{data_path}_chunk_normalize.npz")
    norm_stats = {
        "motion_mean": torch.from_numpy(nd["motion_mean"]),
        "motion_std": torch.from_numpy(nd["motion_std"]),
        "command_mean": torch.from_numpy(nd["command_mean"]),
        "command_std": torch.from_numpy(nd["command_std"]),
    }

    motion_dim = norm_stats["motion_mean"].shape[0]
    command_dim = norm_stats["command_mean"].shape[0]
    condition_dim = command_dim + HISTORY_LEN * motion_dim
    output_dim = FUTURE_LEN * 29

    all_rows: List[dict] = []

    for model_name, ckpt_path in checkpoints:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = FlowMatchingMLP(
            condition_dim=condition_dim,
            output_dim=output_dim,
            hidden_dim=512,
            num_blocks=8,
            time_embed_dim=128,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device).eval()

        print("-" * 80)
        print(f"model={model_name}, checkpoint={ckpt_path}")

        for cid in clip_ids:
            vis = prepare_chunk_playback_data(
                loader=loader,
                model=model,
                clip_id=int(cid),
                frame_offset=frame_offset,
                norm_stats=norm_stats,
                device=device,
                max_chunks=max_chunks,
                inference_batch_size=inference_batch_size,
                inference_mode=inference_mode,
                inference_stride=inference_stride,
                inference_blend=inference_blend,
            )
            metrics = compute_chunk_jitter_metrics(
                vis["gt_joint_pos"],
                vis["pred_joint_pos"],
                boundary_stride=vis["chunk_stride"],
            )

            row = {
                "model": model_name,
                "checkpoint": ckpt_path,
                "clip_id": int(cid),
                "num_chunks": int(vis["num_chunks"]),
                "total_frames": int(vis["total_frames"]),
                "chunk_stride": int(vis["chunk_stride"]),
                "gt_intra_mean": float(metrics["gt_intra_mean"]),
                "gt_inter_mean": float(metrics["gt_inter_mean"]),
                "gt_inter_over_intra": float(metrics["gt_inter_over_intra"]),
                "pred_intra_mean": float(metrics["pred_intra_mean"]),
                "pred_inter_mean": float(metrics["pred_inter_mean"]),
                "pred_inter_over_intra": float(metrics["pred_inter_over_intra"]),
                "pred_over_gt_intra": float(metrics["pred_over_gt_intra"]),
                "pred_over_gt_inter": float(metrics["pred_over_gt_inter"]),
            }
            all_rows.append(row)

    rows_a = [r for r in all_rows if r["model"] == "A"]
    rows_b = [r for r in all_rows if r["model"] == "B"]

    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)

    for tag, rows in [("A", rows_a), ("B", rows_b)]:
        pioi_m, pioi_s = aggregate(rows, "pred_inter_over_intra")
        pi_m, pi_s = aggregate(rows, "pred_inter_mean")
        pn_m, pn_s = aggregate(rows, "pred_intra_mean")
        pgoi_m, pgoi_s = aggregate(rows, "pred_over_gt_inter")
        gtioi_m, gtioi_s = aggregate(rows, "gt_inter_over_intra")

        print(f"model={tag}")
        print(f"  pred_inter_over_intra: {pioi_m:.6f} ± {pioi_s:.6f}")
        print(f"  pred_inter_mean      : {pi_m:.6f} ± {pi_s:.6f}")
        print(f"  pred_intra_mean      : {pn_m:.6f} ± {pn_s:.6f}")
        print(f"  pred_over_gt_inter   : {pgoi_m:.6f} ± {pgoi_s:.6f}")
        print(f"  gt_inter_over_intra  : {gtioi_m:.6f} ± {gtioi_s:.6f}")

    def mean_of(rows: List[dict], key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    delta_pioi = mean_of(rows_b, "pred_inter_over_intra") - mean_of(rows_a, "pred_inter_over_intra")
    delta_pi = mean_of(rows_b, "pred_inter_mean") - mean_of(rows_a, "pred_inter_mean")
    delta_pn = mean_of(rows_b, "pred_intra_mean") - mean_of(rows_a, "pred_intra_mean")
    delta_pgoi = mean_of(rows_b, "pred_over_gt_inter") - mean_of(rows_a, "pred_over_gt_inter")

    print("\nDelta (B - A):")
    print(f"  pred_inter_over_intra: {delta_pioi:+.6f}")
    print(f"  pred_inter_mean      : {delta_pi:+.6f}")
    print(f"  pred_intra_mean      : {delta_pn:+.6f}")
    print(f"  pred_over_gt_inter   : {delta_pgoi:+.6f}")

    if save_csv:
        out_path = Path(save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(all_rows[0].keys()) if all_rows else []
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved per-clip metrics to: {out_path}")


if __name__ == "__main__":
    main()
