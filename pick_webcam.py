#!/usr/bin/env python3
"""
pick_webcam.py — help determine --webcam coordinates for lecture2pdf.

Opens a frame from a video, lets you drag a rectangle around the webcam,
and prints the region as x,y,w,h fractions (ready to paste into
`--webcam`, or into the WEBCAM variable in run.bat, or into launch.py).

Usage:
    python pick_webcam.py lecture.mp4                # frame at 25% of the video
    python pick_webcam.py lecture.mp4 --frame 500    # specific frame
    python pick_webcam.py lecture.mp4 --quiet        # only print "x,y,w,h"

Keys:
    Enter / Space   confirm selection
    R               reset rectangle
    A / D           previous / next frame (±30)
    Esc             cancel
"""
import argparse
import sys

import cv2


def grab_frame(cap, frame_no):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_no)))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--frame", type=int, default=None,
                   help="Frame number to display. Default: 25%% of the video.")
    p.add_argument("--max-display", type=int, default=1280,
                   help="Downscale the preview to this width if the frame is larger.")
    p.add_argument("--quiet", action="store_true",
                   help="Print only the x,y,w,h line (used by launch.py).")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Cannot open: {args.video}", file=sys.stderr)
        sys.exit(1)

    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_no = args.frame if args.frame is not None else max(0, n // 4)

    frame = grab_frame(cap, frame_no)
    if frame is None:
        print(f"Cannot read frame {frame_no}", file=sys.stderr)
        cap.release()
        sys.exit(1)

    h, w = frame.shape[:2]
    scale = min(1.0, args.max_display / float(w))
    disp_w = int(round(w * scale))
    disp_h = int(round(h * scale))

    state = {"start": None, "end": None, "dragging": False, "frame_no": frame_no}

    def render():
        f = grab_frame(cap, state["frame_no"])
        if f is None:
            return None
        fh, fw = f.shape[:2]
        if scale != 1.0:
            f = cv2.resize(f, (int(round(fw * scale)), int(round(fh * scale))),
                           interpolation=cv2.INTER_AREA)
        if state["start"] and state["end"]:
            cv2.rectangle(f, state["start"], state["end"], (0, 0, 255), 2)
        hud = (f"frame {state['frame_no']}/{n}   "
               f"A/D: move frame   R: reset   Enter: OK   Esc: cancel")
        cv2.putText(f, hud, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        return f

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["start"] = (x, y)
            state["end"] = (x, y)
            state["dragging"] = True
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state["end"] = (x, y)
            state["dragging"] = False

    win = "Pick webcam region"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        img = render()
        if img is None:
            print(f"Cannot read frame {state['frame_no']}", file=sys.stderr)
            cv2.destroyAllWindows()
            cap.release()
            sys.exit(1)
        cv2.imshow(win, img)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 32):          # Enter / Space
            if state["start"] and state["end"]:
                break
        elif k in (ord("r"), ord("R")):
            state["start"] = state["end"] = None
        elif k in (ord("a"), ord("A")):
            state["frame_no"] = max(0, state["frame_no"] - 30)
        elif k in (ord("d"), ord("D")):
            state["frame_no"] = min(max(0, n - 1), state["frame_no"] + 30)
        elif k == 27:              # Esc
            cv2.destroyAllWindows()
            cap.release()
            print("Cancelled.", file=sys.stderr)
            sys.exit(2)

    cv2.destroyAllWindows()
    cap.release()

    x0, y0 = state["start"]
    x1, y1 = state["end"]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    if (x1 - x0) < 10 or (y1 - y0) < 10:
        print("Selection too small, cancelled.", file=sys.stderr)
        sys.exit(2)

    # Mouse coords are on the scaled preview; convert back to fractions
    # of the original frame.
    fx = (x0 / scale) / w
    fy = (y0 / scale) / h
    fw = ((x1 - x0) / scale) / w
    fh = ((y1 - y0) / scale) / h
    coords = f"{fx:.4f},{fy:.4f},{fw:.4f},{fh:.4f}"

    if args.quiet:
        print(coords)
        return

    print()
    print(f"Webcam region (frame {w}x{h}):")
    print(f"  {coords}")
    print()
    print("Use it like this:")
    print(f'  venv\\Scripts\\python lecture2pdf.py "{args.video}" '
          f'--webcam {coords} --preview-webcam')
    print()
    print("Or paste it into run.bat:")
    print(f'  set "WEBCAM={coords}"')


if __name__ == "__main__":
    main()