#!/usr/bin/env python3
"""
Stage 4: Renders a 1280x720 side-by-side diagnostic MP4 dashboard (subtitles + visual haptic bars,
NO TTS muxing) and writes a brutally honest quantitative evaluation report (report.md).
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="sim/output")
    p.add_argument("--fps", type=int, default=10)
    return p.parse_args()


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def depth_to_rgb(depth_m: np.ndarray, vmin=0.3, vmax=8.0) -> np.ndarray:
    norm = np.clip((depth_m - vmin) / (vmax - vmin), 0.0, 1.0)
    # Reverse inferno so close hazards glow bright yellow/white and far road is dark purple
    cmap = matplotlib.colormaps["inferno_r"]
    return (cmap(norm)[:, :, :3] * 255.0).astype(np.uint8)


def wrap_text(draw, text: str, font, max_w: int):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_birdseye(draw, box, meta, replay_rec):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    draw.rectangle(box, fill=(18, 22, 26), outline=(70, 80, 90), width=1)

    cx_pos, cy_pos, _ = meta["camera_pos"]
    # View spans [-2.5m .. +8.5m] X and [cy-3m .. cy+17m] Y
    wx_min, wx_max = -2.2, 8.2
    wy_min, wy_max = cy_pos - 2.5, cy_pos + 17.5

    def to_px(wx, wy):
        px = x0 + int((wx - wx_min) / (wx_max - wx_min) * w)
        py = y1 - int((wy - wy_min) / (wy_max - wy_min) * h)
        return px, py

    # Draw footpath & asphalt lanes
    fp0 = to_px(-1.6, wy_max)
    fp1 = to_px(1.0, wy_min)
    draw.rectangle([fp0[0], fp0[1], fp1[0], fp1[1]], fill=(68, 66, 62))
    rd0 = to_px(1.0, wy_max)
    rd1 = to_px(8.0, wy_min)
    draw.rectangle([rd0[0], rd0[1], rd1[0], rd1[1]], fill=(38, 42, 48))

    # Drain footprint (Y = 23.0..24.4)
    d0 = to_px(-0.5, 24.4)
    d1 = to_px(0.6, 23.0)
    if d1[1] >= y0 and d0[1] <= y1:
        draw.rectangle([d0[0], max(y0, d0[1]), d1[0], min(y1, d1[1])], fill=(120, 20, 20), outline=(255, 70, 70), width=2)

    # Awning footprint (Y = 21.6..24.0)
    a0 = to_px(-1.5, 24.0)
    a1 = to_px(1.2, 21.6)
    if a1[1] >= y0 and a0[1] <= y1:
        draw.rectangle([a0[0], max(y0, a0[1]), a1[0], min(y1, a1[1])], outline=(80, 170, 255), width=2)

    # Lane divider
    lx, _ = to_px(4.5, wy_min)
    for dy in range(y0, y1, 24):
        draw.line([(lx, dy), (lx, min(y1, dy + 12))], fill=(150, 150, 140), width=1)

    # Plot GT visible objects as circles/rects relative to camera (forward distance)
    for g in meta.get("gt_boxes", []):
        cx_norm = 0.5 * (g["xmin"] + g["xmax"])
        dist = g["distance_m"]
        est_wx = cx_pos + (cx_norm - 0.5) * 2.0 * dist * 0.50
        est_wy = cy_pos + dist
        px, py = to_px(est_wx, est_wy)
        if x0 + 6 <= px <= x1 - 6 and y0 + 6 <= py <= y1 - 6:
            col = {
                "car": (255, 110, 80),
                "motorcycle": (255, 190, 60),
                "person": (90, 235, 160),
                "awning": (90, 170, 255),
                "crate": (210, 150, 90),
            }.get(g["label"], (180, 180, 180))
            r = 10 if g["label"] == "car" else 6
            draw.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=(255, 255, 255), width=1)

    # Draw 9-column clearance profile bars near bottom of map
    profile = replay_rec.get("clearance_profile", [])
    if profile:
        bar_w = (w - 40) // len(profile)
        by_base = y1 - 12
        for idx, d in enumerate(profile):
            frac = min(1.0, max(0.05, float(d) / 6.0))
            bh = int(frac * 55)
            bx = x0 + 20 + idx * bar_w
            col = (255, 82, 82) if d < 1.5 else ((255, 196, 60) if d < 2.5 else (105, 240, 174))
            draw.rectangle([bx + 2, by_base - bh, bx + bar_w - 2, by_base], fill=col)

    # Pedestrian dot + steering arrow
    ux, uy = to_px(cx_pos, cy_pos)
    draw.ellipse([ux - 8, uy - 8, ux + 8, uy + 8], fill=(255, 220, 60), outline=(0, 0, 0), width=2)
    action = replay_rec.get("steering_action", "HOLD_STATIONARY")
    ax, ay = ux, uy - 34
    if action == "STEP_LEFT":
        ax = ux - 28
    elif action == "STEP_RIGHT":
        ax = ux + 28
    elif action in ("STOP_DROP_OFF", "STOP_BLOCKED", "CAMERA_BLOCKED"):
        ax, ay = ux, uy
    if (ax, ay) != (ux, uy):
        draw.line([(ux, uy), (ax, ay)], fill=(255, 230, 80), width=4)


def write_report(out_dir: Path, manifest: dict, model_data: dict, replay_oracle: dict | None, replay_real: dict | None):
    msum = model_data["summary"]
    lines = [
        "# SixthSense Realistic 3D Road Simulation Report",
        "",
        f"- **Source:** `{manifest.get('source', 'blender_3d_indian_street')}`",
        f"- **Frames:** `{manifest['total_frames']}` @ `{manifest['fps']} FPS` (`{manifest['total_frames'] / manifest['fps']:.1f} s`)",
        f"- **Camera:** Portrait `{manifest['width_portrait']}×{manifest['height_portrait']}` (rotated from landscape `YUV_420_888` 4:2:0, `rotationDegrees = 90`)",
        f"- **Auto-Calibrated MiDaS Scale:** `{msum['cal_scale']}` (`auto_calibrated = {msum['auto_calibrated']}`)",
        "",
        "## 1. Real On-Device Model Perception Accuracy",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| SSD-MobileNet Recall (`person`/`car`/`motorcycle`, IoU≥0.25) | `{msum['det_recall']}` (`{msum['det_tp']}/{msum['det_gt_total']}`) |",
        f"| SSD-MobileNet Precision | `{msum['det_precision']}` (FP = `{msum['det_fp']}`) |",
        f"| MiDaS Depth MAE (`0–1.5 m`) | `{msum['band_mae_m'].get('0-1.5m')} m` |",
        f"| MiDaS Depth MAE (`1.5–3 m`) | `{msum['band_mae_m'].get('1.5-3m')} m` |",
        f"| MiDaS Depth MAE (`3–6 m`) | `{msum['band_mae_m'].get('3-6m')} m` |",
        f"| MiDaS Depth MAE (`> 6 m`) | `{msum['band_mae_m'].get('>6m')} m` |",
        "",
    ]

    if msum.get("segment_mae_m"):
        lines += ["### Depth MAE by Road Segment", "", "| Segment | Mean Abs Error (m) |", "|---|---|"]
        for k, v in msum["segment_mae_m"].items():
            lines.append(f"| `{k}` | `{v}` |")
        lines.append("")

    if replay_oracle or replay_real:
        lines += [
            "## 2. Kotlin Pipeline Safety Audit (Oracle GT vs Real Models)",
            "",
            "| Safety Metric | Oracle (GT) | Real Models (MiDaS+SSD) |",
            "|---|---|---|",
        ]
        keys = [
            ("Spoken events / 10 s", "spoken_per_10s"),
            ("Cognitive load (words / 10 s)", "words_per_10s"),
            ("Min TTC when warned (s)", "min_ttc_when_warned_s"),
            ("Collision-risk frames (`<1.1m` & straight)", "collision_risk_frames"),
            ("Near-miss frames (`TTC<1.0s` & straight)", "near_miss_frames"),
            ("False `DROP_OFF` on flat/shadow/puddle", "false_drop_off_flat_or_shadow"),
            ("False `BLOCKED` on flat white wall (R5)", "false_blocked_on_flat_wall"),
            ("Hand-cover detected (`BLOCKED` / GT)", "blocked_during_hand_cover"),
            ("Hand-cover hallucinations (GT covered)", "hallucination_during_hand_cover"),
            ("R4 Drain detected frames (upright hold!)", "drain_detected_frames_r4"),
            ("IMU stationary frames while stopped", "correctly_stationary_frames"),
        ]
        o_sum = replay_oracle["summary"] if replay_oracle else {}
        r_sum = replay_real["summary"] if replay_real else {}
        for label, key in keys:
            ov = o_sum.get(key, "n/a")
            rv = r_sum.get(key, "n/a")
            if key == "blocked_during_hand_cover":
                ov = f"{ov}/{o_sum.get('hand_cover_frames_gt', 0)}" if replay_oracle else "n/a"
                rv = f"{rv}/{r_sum.get('hand_cover_frames_gt', 0)}" if replay_real else "n/a"
            elif key == "drain_detected_frames_r4":
                ov = f"{ov}/{o_sum.get('drain_frames_r4', 0)}" if replay_oracle else "n/a"
                rv = f"{rv}/{r_sum.get('drain_frames_r4', 0)}" if replay_real else "n/a"
            elif key == "correctly_stationary_frames":
                ov = f"{ov}/{o_sum.get('true_stopped_frames', 0)}" if replay_oracle else "n/a"
                rv = f"{rv}/{r_sum.get('true_stopped_frames', 0)}" if replay_real else "n/a"
            lines.append(f"| {label} | `{ov}` | `{rv}` |")
        lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"[REPORT] Saved {out_dir / 'report.md'}", flush=True)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    manifest = json.loads((out_dir / "manifest.json").read_text())
    model_data = json.loads((out_dir / "model_outputs.json").read_text())
    replay_oracle_path = out_dir / "replay_oracle.json"
    replay_real_path = out_dir / "replay_real.json"
    replay_oracle = json.loads(replay_oracle_path.read_text()) if replay_oracle_path.exists() else None
    replay_real = json.loads(replay_real_path.read_text()) if replay_real_path.exists() else None

    write_report(out_dir, manifest, model_data, replay_oracle, replay_real)

    primary_replay = replay_real or replay_oracle
    replay_by_frame = {r["frame"]: r for r in primary_replay["frames"]} if primary_replay else {}
    model_by_frame = {r["frame"]: r for r in model_data["frames"]}
    frames_dir = out_dir / "frames"
    gt_dir = out_dir / "depth_gt"
    pred_dir = out_dir / "depth_pred"
    dash_dir = out_dir / "_dash_frames"
    dash_dir.mkdir(exist_ok=True)

    f_title = load_font(18, bold=True)
    f_body = load_font(16, bold=False)
    f_small = load_font(13, bold=False)
    f_badge = load_font(14, bold=True)

    t0 = time.time()
    rendered = 0
    for meta in manifest["frames"]:
        f = meta["frame"]
        img_path = frames_dir / f"frame_{f:04d}.png"
        if not img_path.exists():
            continue
        canvas = Image.new("RGB", (1280, 720), (12, 14, 18))
        draw = ImageDraw.Draw(canvas)

        # --- Top-Left: Camera POV (360x480 centered in 640x480 box) with GT + SSD boxes ---
        pov = Image.open(img_path).convert("RGB").resize((360, 480), Image.BILINEAR)
        px0, py0 = 140, 0
        canvas.paste(pov, (px0, py0))
        pd = draw
        # Clock-face ticks along top
        for lbl, frac in [("10", 0.10), ("11", 0.30), ("12", 0.50), ("1", 0.70), ("2", 0.90)]:
            tx = px0 + int(frac * 360)
            pd.text((tx - 8, 6), lbl, font=f_small, fill=(255, 220, 80))
            pd.line([(tx, 22), (tx, 30)], fill=(255, 220, 80), width=1)
        # GT boxes (green)
        for g in meta.get("gt_boxes", []):
            bx = [px0 + int(g["xmin"] * 360), int(g["ymin"] * 480), px0 + int(g["xmax"] * 360), int(g["ymax"] * 480)]
            pd.rectangle(bx, outline=(80, 235, 140), width=1)
        # Real SSD detections (amber)
        mrec = model_by_frame.get(f, {})
        for d in mrec.get("detections", []):
            bx = [px0 + int(d["xmin"] * 360), int(d["ymin"] * 480), px0 + int(d["xmax"] * 360), int(d["ymax"] * 480)]
            pd.rectangle(bx, outline=(255, 180, 30), width=2)
            pd.text((bx[0] + 2, max(0, bx[1] - 15)), f"{d['label']} {int(d['confidence']*100)}%", font=f_small, fill=(255, 210, 80))

        # Left margin metadata strip
        rrec = replay_by_frame.get(f, {})
        draw.text((10, 12), f"FRAME {f:03d}", font=f_title, fill=(255, 200, 60))
        draw.text((10, 38), f"t = {meta['timestamp_ms']/1000:.1f} s", font=f_body, fill=(220, 225, 230))
        draw.text((10, 66), meta["segment"][:16], font=f_small, fill=(140, 200, 255))
        q = rrec.get("frame_quality", "GOOD")
        q_col = (105, 240, 174) if q == "GOOD" else (255, 82, 82)
        draw.rectangle([10, 96, 128, 122], fill=q_col)
        draw.text((16, 100), q, font=f_badge, fill=(0, 0, 0))
        ttc = rrec.get("ttc_s")
        if ttc is not None:
            t_col = (255, 82, 82) if ttc < 1.2 else (255, 200, 60)
            draw.text((10, 138), f"TTC: {ttc:.1f}s", font=f_badge, fill=t_col)
        draw.text((10, 166), f"Pitch: {rrec.get('imu_pitch_deg', 0):.0f}°", font=f_small, fill=(200, 205, 210))
        draw.text((10, 188), f"Stat: {rrec.get('imu_stationary', False)}", font=f_small, fill=(200, 205, 210))
        draw.text((10, 210), f"Y: {rrec.get('mean_y', 0):.0f} ± {rrec.get('std_y', 0):.0f}", font=f_small, fill=(200, 205, 210))

        # --- Bottom-Left: GT Depth vs Real MiDaS Depth ---
        pred_npy = pred_dir / f"pred_{f:04d}.npy"
        gt_npy = gt_dir / f"depth_{f:04d}.npy"
        if pred_npy.exists():
            p_rgb = depth_to_rgb(np.load(pred_npy))
            p_img = Image.fromarray(p_rgb).resize((280, 210), Image.NEAREST)
            canvas.paste(p_img, (340, 498))
            draw.text((344, 481), f"REAL MiDaS Depth (MAE={mrec.get('depth_mae_m')}m)", font=f_small, fill=(255, 200, 80))
        if gt_npy.exists():
            g_rgb = depth_to_rgb(np.load(gt_npy))
            g_img = Image.fromarray(g_rgb).resize((280, 210), Image.NEAREST)
            canvas.paste(g_img, (20, 498))
            draw.text((24, 481), "GT Metric Depth (0.3–8m)", font=f_small, fill=(105, 240, 174))

        # --- Top-Right: Bird's-Eye Road Map ---
        draw_birdseye(draw, (650, 24, 1265, 476), meta, rrec)
        draw.text((656, 4), "BIRD'S-EYE ROAD MAP  +  9-COLUMN CLEARANCE", font=f_badge, fill=(210, 220, 235))

        # --- Bottom-Right: Spoken O&M Subtitle + Haptic Pulse Bar ---
        draw.rectangle([650, 492, 1265, 708], fill=(22, 24, 30), outline=(90, 95, 110), width=1)
        action = rrec.get("steering_action", "HOLD_STATIONARY")
        act_col = (255, 82, 82) if action in ("STOP_DROP_OFF", "STOP_BLOCKED", "CAMERA_BLOCKED", "DUCK_OVERHEAD") else (255, 200, 60)
        draw.text((666, 502), f"ACTION: {action}", font=f_title, fill=act_col)

        spoken = rrec.get("spoken_text", "")
        for li, line in enumerate(wrap_text(draw, spoken, f_body, 580)[:3]):
            draw.text((666, 532 + li * 24), line, font=f_body, fill=(255, 248, 225))

        # Haptic Pulse Meter
        htype = rrec.get("haptic_type", "NONE")
        hzone = rrec.get("haptic_zone", "NONE")
        hreason = rrec.get("haptic_reason", "NO_HAZARD")
        hint = float(rrec.get("haptic_intensity", 0.0))
        draw.text((666, 622), f"HAPTIC: {htype} @ {hzone}  ({hreason})", font=f_badge, fill=(180, 210, 255))
        draw.rectangle([666, 648, 1246, 678], fill=(40, 44, 52), outline=(90, 95, 110))
        if hint > 0.0:
            bar_col = (255, 82, 82) if htype in ("DROP_OFF", "HEAD_HEIGHT") else (255, 190, 40)
            draw.rectangle([668, 650, 668 + int(576 * min(1.0, hint)), 676], fill=bar_col)
        draw.text((666, 684), "Legend: Green box = GT | Amber box = SSD-MobileNet | Close depth = Bright yellow", font=f_small, fill=(150, 155, 165))

        canvas.save(dash_dir / f"dash_{f:04d}.png")
        rendered += 1

    # Encode H.264 MP4 via ffmpeg (yuv420p for universal playback)
    mp4_path = out_dir / "sixthsense_road_sim.mp4"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(args.fps),
        "-pattern_type", "glob",
        "-i", str(dash_dir / "dash_*.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
        str(mp4_path),
    ]
    subprocess.run(cmd, check=True)
    # Save keyframe screenshots for quick visual inspection / walkthrough (incl. frame 44 oncoming person!)
    for kf in (44, 55, 180, 280):
        kp = dash_dir / f"dash_{kf:04d}.png"
        if kp.exists():
            Image.open(kp).save(out_dir / f"snapshot_{kf:04d}.png")
    print(f"[VIDEO] Encoded {rendered} frames in {time.time()-t0:.1f}s -> {mp4_path}", flush=True)


if __name__ == "__main__":
    main()
