#!/usr/bin/env python3
"""
Stage 2: Offline LiteRT model runner mirroring SixthSense's exact Android pipeline.

Supports:
  1. Blender 3D synthetic road dataset (--out-dir sim/output)
  2. Real phone street video (--video path.mp4 --out-dir sim/output_real)

Runs:
  - models/depth_int8.tflite    (MiDaS v2.1 Small, 256x256 FLOAT32, ImageNet normalization)
  - models/obstacle_int8.tflite (SSD-MobileNet v1 INT8, 300x300 UINT8, built-in NMS)

Always decodes from rotated CameraX landscape YUV_420_888 (4:2:0) planes with rotationDegrees=90,
identically to YuvToRgbTensorConverter.kt + DepthCalibrator.kt + LiteRtObstacleDetector.kt.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter  # type: ignore


# Exact copy of LiteRtObstacleDetector.COCO_LABELS
COCO_LABELS = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus",
    6: "train", 7: "truck", 9: "traffic light", 10: "fire hydrant", 12: "stop sign",
    13: "parking meter", 14: "bench", 16: "cat", 17: "dog", 20: "cow",
    26: "backpack", 27: "umbrella", 30: "handbag", 32: "suitcase", 43: "bottle",
    61: "chair", 62: "couch", 63: "potted plant", 64: "bed", 66: "dining table",
    69: "toilet", 71: "tv", 72: "laptop", 76: "cell phone", 84: "book",
}

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
DEFAULT_EPSILON = 0.05
MIN_METERS = 0.2
MAX_METERS = 10.0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="sim/output")
    p.add_argument("--models-dir", type=str, default="models")
    p.add_argument("--video", type=str, default=None, help="Optional real phone street video (mp4/mov)")
    p.add_argument("--video-fps", type=int, default=10)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.45)
    return p.parse_args()


def decode_yuv420_rotated_90_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray, src_w=640, src_h=480) -> np.ndarray:
    """
    Mirrors CameraX rotationDegrees=90 -> upright portrait (640, 480, 3) uint8 RGB
    using the exact BT.601 integer math from YuvToRgbTensorConverter.kt.
    """
    # Upsample U/V 4:2:0 back to full sensor plane (src_h, src_w)
    u_up = np.repeat(np.repeat(u.reshape(src_h // 2, src_w // 2), 2, axis=0), 2, axis=1).astype(np.int32) - 128
    v_up = np.repeat(np.repeat(v.reshape(src_h // 2, src_w // 2), 2, axis=0), 2, axis=1).astype(np.int32) - 128
    y_i = y.reshape(src_h, src_w).astype(np.int32)

    r = np.clip(y_i + ((1436 * v_up) >> 10), 0, 255).astype(np.uint8)
    g = np.clip(y_i - ((352 * u_up + 731 * v_up) >> 10), 0, 255).astype(np.uint8)
    b = np.clip(y_i + ((1815 * u_up) >> 10), 0, 255).astype(np.uint8)
    land = np.stack([r, g, b], axis=-1)  # (480, 640, 3)
    # Rotate CW 90° matching YuvToRgbTensorConverter.kt rot=90
    return np.rot90(land, k=-1)  # (640, 480, 3)


def extract_real_video_to_dataset(video_path: Path, out_dir: Path, target_fps: int, max_frames: int):
    """Converts a real recorded phone video into the exact dataset layout Stage 2-4 expect."""
    frames_dir = out_dir / "frames"
    yuv_dir = out_dir / "yuv"
    for d in (frames_dir, yuv_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Extract frames via ffmpeg scaled/padded cleanly into 480x640 upright portrait
    pattern = str(frames_dir / "frame_%04d.png")
    vf = (
        f"fps={target_fps},"
        "scale=480:640:force_original_aspect_ratio=increase,"
        "crop=480:640"
    )
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-vf", vf]
    if max_frames > 0:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-start_number", "0", pattern]
    subprocess.run(cmd, check=True)

    pngs = sorted(frames_dir.glob("frame_*.png"))
    manifest_frames = []
    imu_50hz = []
    for i, p in enumerate(pngs):
        rgb = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
        land = np.rot90(rgb, k=1).astype(np.float32)
        r, g, b = land[:, :, 0], land[:, :, 1], land[:, :, 2]
        y = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0, 255).astype(np.uint8)
        u_full = np.clip(-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0, 0, 255)
        v_full = np.clip(0.5 * r - 0.418688 * g - 0.081312 * b + 128.0, 0, 255)
        u = u_full.reshape(240, 2, 320, 2).mean(axis=(1, 3)).astype(np.uint8)
        v = v_full.reshape(240, 2, 320, 2).mean(axis=(1, 3)).astype(np.uint8)
        y.tofile(yuv_dir / f"y_{i:04d}.bin")
        u.tofile(yuv_dir / f"u_{i:04d}.bin")
        v.tofile(yuv_dir / f"v_{i:04d}.bin")

        t_ms = i * (1000 // target_fps)
        manifest_frames.append({
            "frame": i,
            "timestamp_ms": t_ms,
            "segment": "REAL_VIDEO",
            "camera_pos": [0.0, float(i) * 0.1, 1.2],
            "pitch_deg": -4.0,
            "yaw_deg": 0.0,
            "roll_deg": 0.0,
            "walking": True,
            "speed_mps": 1.0,
            "occlusion": "UNKNOWN",
            "mean_luma_y": round(float(y.mean()), 2),
            "std_luma_y": round(float(y.std()), 2),
            "gt_boxes": [],
            "nearest_center_dist_m": None,
        })
        # Neutral walking 50 Hz IMU stub (upright chest hold with gentle gait)
        for sub in range(5):
            st_ms = t_ms + sub * 20
            st = st_ms / 1000.0
            imu_50hz.append({
                "timestamp_ms": st_ms,
                "ax": 0.3 * math.sin(2 * math.pi * 0.9 * st),
                "ay": 9.81 + 2.2 * math.sin(2 * math.pi * 1.8 * st),
                "az": 0.7,
                "gx": 0.0,
                "gy": 0.0,
                "gz": 0.0,
                "true_pitch_deg": -4.0,
                "true_walking": True,
            })

    manifest = {
        "source": "real_video",
        "video_path": str(video_path),
        "gt_available": False,
        "width_portrait": 480,
        "height_portrait": 640,
        "width_sensor_landscape": 640,
        "height_sensor_landscape": 480,
        "rotation_degrees": 90,
        "fps": target_fps,
        "total_frames": len(manifest_frames),
        "imu_50hz": imu_50hz,
        "frames": manifest_frames,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[VIDEO] Extracted {len(manifest_frames)} frames from {video_path} -> {out_dir}", flush=True)


def zone_for_center(cx: float, cy: float) -> str:
    if cy < 0.25 and 0.20 <= cx <= 0.80:
        return "UPPER_HEAD"
    if cy > 0.75 and 0.20 <= cx <= 0.80:
        return "LOWER_GROUND"
    if cx < 1.0 / 3.0:
        return "LEFT"
    if cx < 2.0 / 3.0:
        return "CENTER"
    return "RIGHT"


def bbox_iou(a, b) -> float:
    ix1, iy1 = max(a["xmin"], b["xmin"]), max(a["ymin"], b["ymin"])
    ix2, iy2 = min(a["xmax"], b["xmax"]), min(a["ymax"], b["ymax"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a["xmax"] - a["xmin"]) * max(0.0, a["ymax"] - a["ymin"])
    bb = max(0.0, b["xmax"] - b["xmin"]) * max(0.0, b["ymax"] - b["ymin"])
    denom = aa + bb - inter
    return inter / denom if denom > 0 else 0.0


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    models_dir = Path(args.models_dir).resolve()

    if args.video:
        extract_real_video_to_dataset(Path(args.video).resolve(), out_dir, args.video_fps, args.max_frames)

    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}; run Blender stage or pass --video")
    manifest = json.loads(manifest_path.read_text())

    pred_npy_dir = out_dir / "depth_pred"
    pred_bin_dir = out_dir / "depth_pred_bin"
    gt_bin_dir = out_dir / "depth_gt_bin"
    for d in (pred_npy_dir, pred_bin_dir, gt_bin_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load real on-device TFLite models via ai-edge-litert 2.5.0
    depth_interp = Interpreter(model_path=str(models_dir / "depth_int8.tflite"), num_threads=8)
    depth_interp.allocate_tensors()
    d_in = depth_interp.get_input_details()[0]
    d_out = depth_interp.get_output_details()[0]

    det_interp = Interpreter(model_path=str(models_dir / "obstacle_int8.tflite"), num_threads=4)
    det_interp.allocate_tensors()
    o_in = det_interp.get_input_details()[0]
    o_outs = det_interp.get_output_details()

    print(f"[MODELS] MiDaS input={d_in['shape']} {d_in['dtype']} -> {d_out['shape']}", flush=True)
    print(f"[MODELS] SSD   input={o_in['shape']} {o_in['dtype']} -> {[o['shape'].tolist() for o in o_outs]}", flush=True)

    src_w = manifest.get("width_sensor_landscape", 640)
    src_h = manifest.get("height_sensor_landscape", 480)
    yuv_dir = out_dir / "yuv"
    gt_npy_dir = out_dir / "depth_gt"
    has_gt = manifest.get("gt_available", True) and gt_npy_dir.exists()

    auto_calibrated = False
    cal_scale = 1.25
    frame_results = []
    band_errors = {"0-1.5m": [], "1.5-3m": [], "3-6m": [], ">6m": []}
    seg_mae = {}
    det_tp = 0
    det_fp = 0
    det_gt_total = 0
    t0 = time.time()

    frames = manifest["frames"]
    if args.max_frames > 0:
        frames = frames[:args.max_frames]

    for meta in frames:
        f = meta["frame"]
        y_raw = np.fromfile(yuv_dir / f"y_{f:04d}.bin", dtype=np.uint8)
        u_raw = np.fromfile(yuv_dir / f"u_{f:04d}.bin", dtype=np.uint8)
        v_raw = np.fromfile(yuv_dir / f"v_{f:04d}.bin", dtype=np.uint8)
        rgb_upright = decode_yuv420_rotated_90_to_rgb(y_raw, u_raw, v_raw, src_w, src_h)

        # Quick FrameQualityGate luma check (mirrors FrameQualityGate.kt for auto-cal guard!)
        mean_y = float(y_raw.mean())
        std_y = float(y_raw.std())
        spread_y = int(np.percentile(y_raw, 95) - np.percentile(y_raw, 5))
        is_quality_good = not (mean_y < 24.0 or (std_y < 10.0 and spread_y < 28) or (mean_y < 32.0 and std_y < 14.0))

        # --- MiDaS v2.1 Small inference (exact ImageNet normalization) ---
        midas_rgb = np.array(Image.fromarray(rgb_upright).resize((256, 256), Image.BILINEAR), dtype=np.float32)
        midas_norm = ((midas_rgb - IMAGENET_MEAN) / IMAGENET_STD)[np.newaxis, :, :, :]
        depth_interp.set_tensor(d_in["index"], midas_norm)
        depth_interp.invoke()
        raw_disp = depth_interp.get_tensor(d_out["index"]).reshape((256, 256)).astype(np.float32)

        valid_disp = raw_disp[np.isfinite(raw_disp) & (raw_disp > 0)]
        med_raw = float(np.median(valid_disp)) if valid_disp.size > 0 else 0.0
        min_raw = float(valid_disp.min()) if valid_disp.size > 0 else 0.0
        max_raw = float(valid_disp.max()) if valid_disp.size > 0 else 0.0

        # Exact mirror of NavigationForegroundService lower-ground autoCalibratedMiDaS logic
        if not auto_calibrated and is_quality_good and med_raw > 20.0 and std_y >= 14.0:
            lower_band = raw_disp[192:243, 64:192]
            valid_low = lower_band[np.isfinite(lower_band) & (lower_band > 0)]
            cal_disp = float(np.median(valid_low)) if valid_low.size >= 16 else med_raw
            expected_ground = 1.15 / math.sin(math.radians(32.0))
            cal_scale = expected_ground * (cal_disp + DEFAULT_EPSILON)
            auto_calibrated = True
            print(
                f"[CAL] Auto-calibrated MiDaS lower-ground on frame {f}: "
                f"low_med={cal_disp:.1f} (full_med={med_raw:.1f}) -> scale={cal_scale:.1f}",
                flush=True,
            )

        pred_m = np.where(
            np.isfinite(raw_disp) & (raw_disp > 0),
            np.clip(cal_scale / (raw_disp + DEFAULT_EPSILON), MIN_METERS, MAX_METERS),
            MAX_METERS,
        ).astype(np.float32)

        np.save(pred_npy_dir / f"pred_{f:04d}.npy", pred_m)
        pred_m.astype("<f4").tofile(pred_bin_dir / f"pred_{f:04d}.bin")

        # --- SSD-MobileNet v1 INT8 inference ---
        ssd_rgb = np.array(Image.fromarray(rgb_upright).resize((300, 300), Image.BILINEAR), dtype=np.uint8)
        det_interp.set_tensor(o_in["index"], ssd_rgb[np.newaxis, :, :, :])
        det_interp.invoke()
        boxes = det_interp.get_tensor(o_outs[0]["index"])[0]
        classes = det_interp.get_tensor(o_outs[1]["index"])[0]
        scores = det_interp.get_tensor(o_outs[2]["index"])[0]
        count = int(det_interp.get_tensor(o_outs[3]["index"])[0])
        count = max(0, min(count, len(scores)))

        detections = []
        for i in range(count):
            sc = float(scores[i])
            if not math.isfinite(sc) or sc < args.conf:
                continue
            ymin, xmin, ymax, xmax = [float(np.clip(v, 0.0, 1.0)) for v in boxes[i]]
            bw, bh = xmax - xmin, ymax - ymin
            if bw <= 0.01 or bh <= 0.01 or (bw * bh) > 0.72:
                continue
            cid = int(classes[i])
            label = COCO_LABELS.get(cid, f"object_{cid}")
            cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            detections.append({
                "label": label,
                "classId": cid,
                "confidence": round(sc, 4),
                "zone": zone_for_center(cx, cy),
                "ymin": round(ymin, 4),
                "xmin": round(xmin, 4),
                "ymax": round(ymax, 4),
                "xmax": round(xmax, 4),
            })

        # --- Compare against GT depth & boxes if available ---
        frame_mae = None
        corr = None
        gt_npy = gt_npy_dir / f"depth_{f:04d}.npy"
        if has_gt and gt_npy.exists():
            gt_m = np.load(gt_npy).astype(np.float32)
            gt_m.astype("<f4").tofile(gt_bin_dir / f"depth_{f:04d}.bin")
            if is_quality_good:
                mask = (gt_m > 0.3) & (gt_m < 10.0)
                if mask.any():
                    err = np.abs(pred_m[mask] - gt_m[mask])
                    frame_mae = round(float(err.mean()), 3)
                    seg = meta["segment"]
                    seg_mae.setdefault(seg, []).append(frame_mae)
                    for name, lo, hi in [("0-1.5m", 0.3, 1.5), ("1.5-3m", 1.5, 3.0), ("3-6m", 3.0, 6.0), (">6m", 6.0, 10.0)]:
                        bm = (gt_m >= lo) & (gt_m < hi)
                        if bm.any():
                            band_errors[name].append(float(np.abs(pred_m[bm] - gt_m[bm]).mean()))
                    # Pearson correlation between inverse GT depth and raw MiDaS disparity
                    inv_gt = 1.0 / np.clip(gt_m[mask], 0.3, 10.0)
                    r_val = raw_disp[mask]
                    if inv_gt.std() > 1e-5 and r_val.std() > 1e-5:
                        corr = round(float(np.corrcoef(inv_gt, r_val)[0, 1]), 3)

            # Match SSD detections vs COCO-detectable GT boxes (person, car, motorcycle)
            coco_gt = [g for g in meta.get("gt_boxes", []) if g["label"] in ("person", "car", "motorcycle")]
            det_gt_total += len(coco_gt)
            matched_gt = set()
            for det in detections:
                hit = False
                for gi, g in enumerate(coco_gt):
                    if gi in matched_gt:
                        continue
                    if det["label"] == g["label"] and bbox_iou(det, g) >= 0.25:
                        matched_gt.add(gi)
                        hit = True
                        break
                if hit:
                    det_tp += 1
                else:
                    det_fp += 1

        frame_results.append({
            "frame": f,
            "timestamp_ms": meta["timestamp_ms"],
            "segment": meta["segment"],
            "raw_disp_min": round(min_raw, 2),
            "raw_disp_med": round(med_raw, 2),
            "raw_disp_max": round(max_raw, 2),
            "cal_scale": round(cal_scale, 2),
            "depth_mae_m": frame_mae,
            "inv_depth_corr": corr,
            "detections": detections,
        })

        if (len(frame_results)) % 50 == 0 or len(frame_results) == len(frames):
            rate = len(frame_results) / max(time.time() - t0, 1e-3)
            print(f"[INFER] {len(frame_results)}/{len(frames)} frames ({rate:.2f} fps) mae={frame_mae} dets={len(detections)}", flush=True)

    summary = {
        "auto_calibrated": auto_calibrated,
        "cal_scale": round(cal_scale, 2),
        "band_mae_m": {k: (round(float(np.mean(v)), 3) if v else None) for k, v in band_errors.items()},
        "segment_mae_m": {k: round(float(np.mean(v)), 3) for k, v in seg_mae.items()},
        "det_tp": det_tp,
        "det_fp": det_fp,
        "det_gt_total": det_gt_total,
        "det_recall": round(det_tp / det_gt_total, 3) if det_gt_total > 0 else None,
        "det_precision": round(det_tp / (det_tp + det_fp), 3) if (det_tp + det_fp) > 0 else None,
    }
    (out_dir / "model_outputs.json").write_text(json.dumps({"summary": summary, "frames": frame_results}, indent=2))
    print(f"[SUMMARY] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
