#!/usr/bin/env python3
"""
lecture2pdf — Convert a recorded lecture video (PowerPoint slides + lecturer webcam)
into a single PDF where each page is one slide.

How it works:
  1. Auto-detect the webcam region by accumulating frame-to-frame motion across the
     video. The webcam area has continuous motion (lecturer moving), while the slide
     area only changes when the slide actually changes. The densest motion cluster
     in a corner is treated as the webcam and masked out.
  2. Walk through the video at low FPS. For each sampled frame, compare it to the
     last captured slide using TWO metrics:
       a) HSV color histogram correlation — catches color/layout changes.
       b) Structural diff: %% of pixels that changed in a downscaled grayscale
          version of the frame — catches text/content changes even when the slide
          template (background, header, layout) is identical.
     A slide change is suspected if EITHER metric crosses its threshold
     (--sensitivity for color, --diff-threshold for structure).
  3. Wait for --stable-frames consecutive similar frames (structural diff below
     --stable-diff) to confirm the new slide has settled (avoids capturing
     mid-transition frames and PowerPoint animations).
  4. Deduplicate against ALL previously captured slides using structural diff.
     If the new slide differs from an earlier one by less than --dedup-diff %% of
     pixels, it is dropped (handles A->B->A revisits and accidental re-captures).
  5. Write all unique slides to a single PDF, one slide per page.

Usage:
    python lecture2pdf.py lecture.mp4
    python lecture2pdf.py lecture.mp4 -o slides.pdf
    python lecture2pdf.py lecture.mp4 --webcam 0.7,0.0,0.3,0.3   # manual webcam (x,y,w,h as fractions)
    python lecture2pdf.py lecture.mp4 --no-auto-webcam            # disable auto-detect
    python lecture2pdf.py lecture.mp4 --diff-threshold 0.5        # more sensitive to text changes
    python lecture2pdf.py lecture.mp4 --preview-webcam            # save mask + motion heatmap
    python lecture2pdf.py lecture.mp4 --save-frames               # also save slide PNGs

Tuning:
  - If slides are missed (especially text-only changes on the same template):
      lower --diff-threshold (e.g. 0.5) or --stable-frames (e.g. 2).
  - If duplicates appear (same slide captured twice):
      lower --dedup-diff (e.g. 0.15) or raise --stable-diff (e.g. 0.6).
  - If a transition/animation frame is captured:
      raise --stable-frames (e.g. 4) or lower --stable-diff (e.g. 0.25).
  - If the webcam area triggers false slide changes:
      use --preview-webcam to verify the mask (it also saves a motion heatmap),
      or --webcam x,y,w,h to set it manually.

Troubleshooting webcam detection:
  - Run with --preview-webcam. You'll get two PNGs next to the PDF:
      <name>_webcam_mask.png      — overlay of the detected region on a real frame
      <name>_motion_heatmap.png   — accumulated motion across the video
    The heatmap shows where the motion actually is; if the lecturer is barely
    moving, detection can fail — use --webcam x,y,w,h manually.
  - The detector logs every candidate blob and its score, so you can see why a
    region was accepted or rejected.
"""

import argparse
import sys
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import img2pdf


# ---------- helpers ----------

def log(msg):
    print(msg, flush=True)


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if fps <= 0:
        fps = 25.0
        log("  WARNING: could not read FPS, assuming 25.")

    # Frame count is unreliable on some containers/codecs (H.265/HEVC, AV1,
    # some OBS recordings return 0 or -1). Fall back to counting via grab(),
    # which is fast (no decoding) and then reopen the file for a clean state.
    if nframes <= 0:
        log("  WARNING: frame count unavailable, scanning...")
        n = 0
        while cap.grab():
            n += 1
        cap.release()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot reopen video after scan: {path}")
        nframes = n
        log(f"    Counted {nframes} frames.")

    if w <= 0 or h <= 0:
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    return cap, fps, nframes, w, h


def hsv_hist(hsv_frame, keep_mask=None):
    """HSV histogram. keep_mask: 255 where pixels should be counted, 0 where ignored."""
    hist = cv2.calcHist([hsv_frame], [0, 1], keep_mask, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def hist_corr(h1, h2):
    return cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)


def all_pairs_similar(hists, threshold):
    n = len(hists)
    for i in range(n):
        for j in range(i + 1, n):
            if hist_corr(hists[i], hists[j]) < threshold:
                return False
    return True


# ---------- structural comparison ----------
# Works on downscaled grayscale frames with the webcam area blacked out.
# Returns the percentage of pixels that differ between two frames (0..100).
# Unlike HSV histograms, this catches text/content changes even when the
# slide template (colors, layout) is identical.

SIGNATURE_W = 480      # width for the downscaled signature; tall enough to keep text readable
NOISE_THRESHOLD = 25   # absdiff below this is considered sensor noise


def frame_signature(frame_bgr, webcam_mask_full):
    """Downscaled grayscale frame with the webcam area blacked out."""
    h, w = frame_bgr.shape[:2]
    scale = SIGNATURE_W / w
    small_w = SIGNATURE_W
    small_h = max(1, int(h * scale))
    small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    if webcam_mask_full is not None:
        smask = cv2.resize(webcam_mask_full, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
        small[smask > 0] = (0, 0, 0)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def frame_diff_pct(sig1, sig2):
    """Percentage of pixels that differ between two signatures (0..100)."""
    diff = cv2.absdiff(sig1, sig2)
    _, diff_bin = cv2.threshold(diff, NOISE_THRESHOLD, 255, cv2.THRESH_BINARY)
    changed = float(np.count_nonzero(diff_bin))
    total = float(diff_bin.size)
    return changed / total * 100.0 if total > 0 else 0.0


def all_sigs_stable(sigs, max_diff_pct):
    """True if every pair of signatures differs by less than max_diff_pct."""
    n = len(sigs)
    for i in range(n):
        for j in range(i + 1, n):
            if frame_diff_pct(sigs[i], sigs[j]) > max_diff_pct:
                return False
    return True


# ---------- webcam auto-detection ----------

def auto_detect_webcam(cap, nframes, w, h, n_samples=60, save_debug_path=None):
    """
    Detect the webcam region by accumulating frame-to-frame motion.
    Returns a mask (uint8, h x w) where 255 = webcam (to ignore), 0 = slides.
    Returns None if no clear webcam region is found.

    Sampling is sequential (grab-and-decode every Nth frame), NOT random seeks:
    on codecs with sparse keyframes (H.265 etc.) random seeks often return the
    same keyframe repeatedly, which makes motion_sum zero and detection fails.
    """
    log("[*] Auto-detecting webcam region...")
    if nframes < 4:
        log("    Skipping: video too short.")
        return None

    n_samples = min(n_samples, max(2, nframes - 1))
    stride = max(1, nframes // n_samples)

    sample_w = 160
    scale = sample_w / w
    sample_h = max(1, int(h * scale))

    motion_sum = None
    prev_gray = None
    samples_read = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    current = 0
    while current < nframes and samples_read < n_samples:
        take = (current % stride == 0) or (current == nframes - 1)
        if take:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            samples_read += 1
            small = cv2.resize(frame, (sample_w, sample_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                _, diff = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
                if motion_sum is None:
                    motion_sum = diff.astype(np.float32)
                else:
                    motion_sum += diff
            prev_gray = gray
        else:
            if not cap.grab():
                break
        current += 1

    if motion_sum is None or samples_read < 2:
        log(f"    Not enough usable samples ({samples_read}).")
        return None

    motion_norm = cv2.normalize(motion_sum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    motion_blurred = cv2.GaussianBlur(motion_norm, (9, 9), 0)

    if save_debug_path is not None:
        try:
            cv2.imwrite(str(save_debug_path), motion_norm)
            log(f"    Motion heatmap saved: {save_debug_path}")
        except Exception as e:
            log(f"    WARNING: could not save motion heatmap: {e}")

    max_motion = int(motion_blurred.max())
    if max_motion == 0:
        log("    No motion detected anywhere (lecturer never moved?).")
        return None

    # Adaptive threshold: 40% of the maximum accumulated motion, floor at 30.
    # Much more tolerant of small motion than the previous max(80, p85).
    thresh_val = max(30, int(max_motion * 0.4))
    _, binary = cv2.threshold(motion_blurred, thresh_val, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.dilate(binary, kernel, iterations=1)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels <= 1:
        log("    No concentrated motion blob found.")
        return None

    frame_area = sample_w * sample_h
    corners = [(0, 0), (sample_w, 0), (0, sample_h), (sample_w, sample_h)]
    diag = np.hypot(sample_w, sample_h)

    best_score = -1.0
    best_label = -1
    log(f"    Analyzing {n_labels - 1} motion blob(s):")
    for lbl in range(1, n_labels):
        x, y, ww, hh, area = stats[lbl]
        if area < frame_area * 0.003:
            continue
        if area > frame_area * 0.60:
            continue
        cx, cy = centroids[lbl]
        min_corner_dist = min(np.hypot(cx - cx0, cy - cy0) for cx0, cy0 in corners) / diag

        aspect = ww / max(1, hh)
        aspect_penalty = 1.0 if 0.4 <= aspect <= 2.5 else 0.5

        size_score = min(area / (frame_area * 0.15), 1.0)
        corner_score = 1.0 - min(min_corner_dist, 1.0)
        score = size_score * (0.4 + 0.6 * corner_score) * aspect_penalty

        log(f"      blob {lbl}: pos=({x},{y}) {ww}x{hh} area={area} "
            f"aspect={aspect:.2f} corner={min_corner_dist:.2f} score={score:.3f}")
        if score > best_score:
            best_score = score
            best_label = lbl

    if best_label < 0 or best_score < 0.05:
        log(f"    No webcam region detected (best score {best_score:.3f}). "
            f"Use --webcam x,y,w,h to override.")
        return None

    x, y, ww, hh, area = stats[best_label]
    # Generous padding — the motion blob is smaller than the actual webcam panel,
    # so add at least 15% of the smaller side, plus a floor of 6 px at sample res.
    pad = max(6, int(min(ww, hh) * 0.15))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(sample_w, x + ww + pad)
    y1 = min(sample_h, y + hh + pad)

    fx0 = max(0, int(x0 / scale))
    fy0 = max(0, int(y0 / scale))
    fx1 = min(w, int(x1 / scale))
    fy1 = min(h, int(y1 / scale))

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[fy0:fy1, fx0:fx1] = 255

    log(f"    Webcam region: ({fx0},{fy0})-({fx1},{fy1}), "
        f"{fx1-fx0}x{fy1-fy0} = {(fx1-fx0)*(fy1-fy0)/(w*h)*100:.1f}% of frame.")
    return mask


def manual_webcam_mask(w, h, spec):
    parts = [float(v) for v in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--webcam must be x,y,w,h fractions, got: {spec}")
    fx, fy, fw, fh = parts
    x0 = max(0, int(fx * w))
    y0 = max(0, int(fy * h))
    x1 = min(w, int((fx + fw) * w))
    y1 = min(h, int((fy + fh) * h))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    log(f"[*] Manual webcam region: ({x0},{y0})-({x1},{y1}).")
    return mask


# ---------- main pipeline ----------

def process_video(args):
    in_path = Path(args.input)
    if not in_path.exists():
        log(f"ERROR: input file not found: {in_path}")
        sys.exit(1)

    out_path = Path(args.output) if args.output else in_path.with_suffix(".pdf")
    if out_path.suffix.lower() != ".pdf":
        out_path = out_path.with_suffix(".pdf")

    cap, fps, nframes, w, h = open_video(in_path)
    duration = nframes / fps if fps else 0
    log(f"[*] Video: {in_path.name}")
    log(f"    {w}x{h}, {fps:.2f} fps, {nframes} frames, {duration/60:.1f} min")

    # 1) Webcam mask
    webcam_mask = None
    if args.webcam:
        webcam_mask = manual_webcam_mask(w, h, args.webcam)
    elif args.auto_webcam:
        heatmap_path = (out_path.with_name(out_path.stem + "_motion_heatmap.png")
                        if args.preview_webcam else None)
        webcam_mask = auto_detect_webcam(cap, nframes, w, h, save_debug_path=heatmap_path)
        if webcam_mask is None:
            log("    Proceeding without webcam mask. "
                "Run with --preview-webcam to inspect the motion heatmap, "
                "or pass --webcam x,y,w,h manually.")

    if args.preview_webcam:
        cap.set(cv2.CAP_PROP_POS_FRAMES, nframes // 4)
        ok, frame = cap.read()
        if ok and frame is not None:
            base = frame.copy()
            if webcam_mask is not None:
                overlay = base.copy()
                overlay[webcam_mask > 0] = (0, 0, 255)
                base = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
            preview_path = out_path.with_name(out_path.stem + "_webcam_mask.png")
            cv2.imwrite(str(preview_path), base)
            log(f"    Webcam mask preview saved: {preview_path}")

    # 2) Prepare small-frame pipeline for change detection
    sample_w = 320
    scale = sample_w / w
    sample_h = max(1, int(h * scale))
    # keep_mask: 255 where we want to count pixels (slides), 0 in webcam area
    if webcam_mask is not None:
        small_keep_mask = cv2.resize(webcam_mask, (sample_w, sample_h))
        small_keep_mask = cv2.bitwise_not(small_keep_mask)  # 255 = keep, 0 = ignore
    else:
        small_keep_mask = None

    step_frames = max(1, int(round(fps / args.sample_fps)))
    log(f"[*] Sampling every {step_frames} frames (~{fps/step_frames:.2f} fps)")

    captured = []          # list of (timestamp_sec, frame_bgr)
    captured_hists = []    # parallel: HSV hist of each captured slide
    captured_sigs = []     # parallel: grayscale signature of each captured slide

    last_slide_hist = None
    last_slide_sig = None
    recent_sigs = []       # signatures sampled since last "potential change"
    STABLE_N = args.stable_frames
    FORCE_N = STABLE_N * 4  # if we've been "changing" for too long, capture best-effort

    frame_idx = 0
    last_progress = -1
    t_start = time.time()

    # Read sequentially (faster than seeking)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx % step_frames != 0:
                frame_idx += 1
                continue

            small = cv2.resize(frame, (sample_w, sample_h))
            small_hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = hsv_hist(small_hsv, small_keep_mask)

            sig = frame_signature(frame, webcam_mask)

            if last_slide_hist is None:
                # First sampled frame = first slide
                captured.append((frame_idx / fps, frame.copy()))
                captured_hists.append(hist)
                captured_sigs.append(sig)
                last_slide_hist = hist
                last_slide_sig = sig
                recent_sigs = [sig]
                frame_idx += 1
                continue

            corr_to_last_slide = hist_corr(last_slide_hist, hist)
            diff_to_last_slide = frame_diff_pct(last_slide_sig, sig)

            # Slide change is detected by EITHER a color histogram shift OR a
            # structural (text/content) shift. The OR is important: slides that
            # share a template but differ in text keep a high histogram correlation,
            # so only the structural comparison catches them.
            changed = (corr_to_last_slide < args.sensitivity) or (diff_to_last_slide > args.diff_threshold)

            if not changed:
                # Same slide as before; reset transition buffer
                recent_sigs = [sig]
            else:
                # Slide has changed since last capture. Wait for stability.
                recent_sigs.append(sig)
                settled = False
                if len(recent_sigs) >= STABLE_N:
                    last_n = recent_sigs[-STABLE_N:]
                    if all_sigs_stable(last_n, args.stable_diff):
                        settled = True
                elif len(recent_sigs) >= FORCE_N:
                    # Been in transition too long; capture best-effort
                    settled = True

                if settled:
                    # Dedup against ALL previously captured slides using structural
                    # comparison. If the new slide is almost identical to an earlier
                    # one (e.g. lecturer returned to a previous slide), skip it.
                    is_dup = any(frame_diff_pct(s, sig) < args.dedup_diff
                                 for s in captured_sigs)
                    if not is_dup:
                        captured.append((frame_idx / fps, frame.copy()))
                        captured_hists.append(hist)
                        captured_sigs.append(sig)
                        log(f"    [{len(captured):3d}] slide at {frame_idx/fps/60:6.2f} min "
                            f"(corr={corr_to_last_slide:.3f}, diff={diff_to_last_slide:.2f}%)")
                    else:
                        log(f"    [   ] dup skipped at {frame_idx/fps/60:6.2f} min "
                            f"(corr={corr_to_last_slide:.3f}, diff={diff_to_last_slide:.2f}%)")
                    last_slide_hist = hist
                    last_slide_sig = sig
                    recent_sigs = [sig]

            # Progress
            pct = int(frame_idx / max(1, nframes) * 100)
            if pct != last_progress and pct % 5 == 0:
                last_progress = pct
                elapsed = time.time() - t_start
                processed_sec = frame_idx / fps
                speed = processed_sec / max(0.1, elapsed) if elapsed else 0
                log(f"    {pct:3d}%  ({processed_sec/60:5.1f}/{duration/60:.1f} min, "
                    f"{speed:.1f}x realtime)")

            frame_idx += 1
    finally:
        cap.release()

    elapsed = time.time() - t_start
    log(f"[*] Captured {len(captured)} unique slides in {elapsed:.1f}s "
        f"({duration/max(0.1,elapsed):.1f}x realtime).")

    if not captured:
        log("ERROR: no slides captured. Try lowering --sensitivity or --diff-threshold.")
        sys.exit(1)

    # 3) Assemble PDF
    frames_dir = out_path.with_suffix("") if args.save_frames else None
    if frames_dir:
        frames_dir.mkdir(exist_ok=True)

    log(f"[*] Writing PDF: {out_path}")
    pdf_bytes = []
    for i, (ts, frame) in enumerate(captured):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        if frames_dir:
            img.save(str(frames_dir / f"slide_{i+1:03d}.png"))
        buf = BytesIO()
        img.save(buf, format="PNG")
        pdf_bytes.append(buf.getvalue())

    with open(out_path, "wb") as f:
        f.write(img2pdf.convert(pdf_bytes))

    log(f"[*] Done. {len(captured)} slides -> {out_path}")
    log(f"    Size: {out_path.stat().st_size / 1024 / 1024:.1f} MB")


# ---------- CLI ----------

def parse_args():
    p = argparse.ArgumentParser(
        description="Convert a lecture recording (slides + webcam) into a PDF of slides.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", help="Input video file (mp4, mkv, ...)")
    p.add_argument("-o", "--output", default=None,
                   help="Output PDF path. Default: <input>.pdf next to the video.")
    p.add_argument("--sample-fps", type=float, default=4.0,
                   help="Sampling rate for change detection (frames per second).")
    p.add_argument("--sensitivity", type=float, default=0.65,
                   help="Color-histogram slide-change threshold (0..1). Lower = more sensitive. "
                        "Correlation below this = slide changed. This catches color/layout changes.")
    p.add_argument("--diff-threshold", type=float, default=1.0,
                   help="Structural slide-change threshold in %% of changed pixels (0..100). "
                        "If a frame differs from the last captured slide by MORE than this %% of "
                        "pixels, a slide change is suspected. Catches text/content changes even "
                        "when the slide template (colors) is identical. Lower = more sensitive "
                        "(e.g. 0.5). Default 1.0.")
    p.add_argument("--stable-frames", type=int, default=3,
                   help="Consecutive similar frames required to confirm a new slide.")
    p.add_argument("--stable-diff", type=float, default=0.4,
                   help="Stability threshold in %% (0..100). Two frames are 'the same slide' "
                        "if they differ by less than this %% of pixels. Used to confirm a new "
                        "slide has settled (avoids capturing mid-transition frames).")
    p.add_argument("--dedup-diff", type=float, default=0.3,
                   help="Dedup threshold in %% (0..100). A new slide is considered a duplicate "
                        "of an earlier one if they differ by less than this %% of pixels. "
                        "Handles A->B->A revisits. Lower = more aggressive dedup (e.g. 0.15).")
    p.add_argument("--auto-webcam", dest="auto_webcam", action="store_true", default=True,
                   help="Auto-detect webcam region (default on).")
    p.add_argument("--no-auto-webcam", dest="auto_webcam", action="store_false",
                   help="Disable webcam auto-detection.")
    p.add_argument("--webcam", default=None,
                   help="Manual webcam region as x,y,w,h fractions (e.g. 0.7,0.0,0.3,0.3). "
                        "Overrides auto-detection.")
    p.add_argument("--preview-webcam", action="store_true",
                   help="Save <output>_webcam_mask.png (overlay) and "
                        "<output>_motion_heatmap.png (accumulated motion) for debugging.")
    p.add_argument("--save-frames", action="store_true",
                   help="Also save individual slide PNGs next to the PDF.")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        process_video(args)
    except KeyboardInterrupt:
        log("\nInterrupted.")
        sys.exit(130)
    except Exception as e:
        log(f"ERROR: {e}")
        raise


if __name__ == "__main__":
    main()