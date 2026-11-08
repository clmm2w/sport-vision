"""Hands-free frontal pull-up test: raise hand, mount, hang, count, release."""

import argparse
from contextlib import ExitStack
from math import isfinite
from pathlib import Path
import sys
from time import monotonic

import cv2
import numpy as np

from gym_station import CameraFeed
from pullup_session import PullUpSession
from pullup_vision import PullUpVision
from situp_demo import DEFAULT_MODEL, draw_overlay, open_preview
from situp_recording import AttemptVideo
from situp_speech import CameraSpeech, TestSpeech as PullUpSpeech

ROOT = Path(__file__).resolve().parent
DEFAULT_FACE_MODEL = ROOT / "models" / "face_landmarker.task"
WINDOW = "Pull-up test"


def overlay(frame, vision, session, now):
    line = vision.bar.line
    if line:
        cv2.line(frame, (round(line.x1), round(line.y1)), (round(line.x2), round(line.y2)), (255, 180, 0), 3)
    if vision.chin:
        cv2.circle(frame, tuple(round(v) for v in vision.chin), 5, (0, 180, 255), -1)
    if session.phase == "finished":
        score = ("No score - test did not start" if session.started_at is None
                 else f"Pull-ups: {session.count} | Time: {session.elapsed(now):.1f}s")
        lines = ["Test results", score,
                 f"End: {session.reason} | {'Needs review' if session.reviews else 'Confirmed'}",
                 "; ".join(session.reviews), "Leave area for next athlete | Space: reset | Q / Esc: quit"]
    else:
        lines = [f"{session.phase} | Pull-ups: {session.count} | Time: {session.elapsed(now):.1f}s",
                 session.counter.phase if session.phase == "running" else "Raise hand -> mount bar -> hang -> start",
                 session.feedback, "Q: end test | Esc: quit"]
        if session.reviews:
            lines.append("Needs review: " + "; ".join(session.reviews))
    # Match the shared overlay's font metrics so feedback remains readable on small feeds.
    height, width = frame.shape[:2]
    font_scale = max(0.45, min(width, height) / 700)
    available = width - round(24 * font_scale)
    wrapped = []
    for line in lines:
        current = ""
        for word in line.split():
            candidate = f"{current} {word}".strip()
            if current and cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0][0] > available:
                wrapped.append(current)
                current = word
            else:
                current = candidate
        wrapped.append(current)
    draw_overlay(frame, vision.landmarks, wrapped[:max(1, int(height / (30 * font_scale)) - 1)])


def run(args):
    live = args.camera is not None
    session = PullUpSession()
    recording = AttemptVideo(ROOT / "output" / "pullups" if args.record else None)
    writer = None
    frame = np.zeros((720, 960, 3), dtype=np.uint8)
    now = 0.0
    last_capture = None
    last_timestamp = -1
    frame_number = 0
    generation = session.generation
    window_open = False
    with ExitStack() as stack:
        vision = stack.enter_context(PullUpVision(args.model, args.face_model, session.config))
        speaker = stack.enter_context(CameraSpeech()) if live and not args.silent else None
        speech = PullUpSpeech(speaker) if speaker else None
        if live:
            source = stack.enter_context(CameraFeed(args.camera))
            origin = monotonic()
            fps = None
        else:
            capture = cv2.VideoCapture(str(args.video))
            stack.callback(capture.release)
            if not capture.isOpened():
                raise ValueError(f"Cannot open video: {args.video}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not isfinite(fps) or fps <= 0:
                raise ValueError("Video FPS unavailable; re-export as MP4")
        def events():
            for kind, text in session.drain_events():
                print(f"{now:.3f}s | {kind} | {text}", flush=True)
                if speech:
                    speech.event(kind, text)
            if speech:
                speech.poll()
        try:
            if args.preview:
                open_preview(WINDOW, frame)
                window_open = True
            while True:
                loop_started = monotonic()
                fresh = False
                if live:
                    now = monotonic() - origin
                    latest = source.latest
                    if latest is not None and latest[0] != last_capture:
                        last_capture, raw = latest
                        now = last_capture - origin
                        frame = raw.copy()
                        fresh = True
                    timeout = monotonic() - (last_capture if last_capture is not None else origin)
                    if source.error or timeout > (5.0 if last_capture is None else 1.0):
                        if session.phase != "finished":
                            session.review(source.error or "Camera frame timeout")
                            session.finish(now, "equipment_interrupted")
                            recording.finish()
                            events()
                        # Show a persistent result even when the camera is unavailable.
                        overlay(frame, vision, session, now)
                        fresh = False
                else:
                    ok, raw = capture.read()
                    if not ok:
                        if session.phase != "finished":
                            session.finish(now, "video_truncated")
                            events()
                        break
                    frame = raw.copy()
                    now = frame_number / fps
                    frame_number += 1
                    fresh = True
                if fresh:
                    timestamp = max(last_timestamp + 1, round(now * 1000))
                    last_timestamp = timestamp
                    observation = vision.observe(frame, timestamp, now, running=session.phase == "running")
                    session.update(observation, now, auto_reset=live)
                    events()
                    if generation != session.generation:
                        generation = session.generation
                        vision.reset()
                    overlay(frame, vision, session, now)
                    if session.phase == "running":
                        recording.write(frame, now, "pullups")
                    elif session.phase == "finished":
                        recording.finish()
                    if args.output:
                        if writer is None:
                            args.output.parent.mkdir(parents=True, exist_ok=True)
                            # Exclusive reservation prevents accidental overwrite, including races.
                            with args.output.open("xb"):
                                pass
                            h, w = frame.shape[:2]
                            writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w-w%2, h-h%2))
                            if not writer.isOpened():
                                raise ValueError("Cannot open output MP4 encoder")
                        h, w = frame.shape[:2]
                        writer.write(frame[:h-h%2, :w-w%2])
                if speech:
                    speech.poll()
                if args.preview:
                    cv2.imshow(WINDOW, frame)
                    delay = 10 if live else max(1, round((1 / fps - (monotonic() - loop_started)) * 1000))
                    key = cv2.waitKey(delay) & 0xFF
                    closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                    if key == 27 or closed:
                        if session.phase != "finished":
                            session.finish(now, "manual")
                            events()
                        break
                    if key in (ord("q"), ord("Q")):
                        if session.phase == "finished":
                            break
                        session.finish(now, "manual")
                        recording.finish()
                        events()
                        overlay(frame, vision, session, now)
                        if not live:
                            break
                    if key == ord(" ") and session.phase == "finished" and live:
                        session.reset()
                        vision.reset()
                        generation = session.generation
                # Video output is one attempt; never start a second person in the same file.
                if not live and session.phase == "finished":
                    break
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            if session.phase != "finished":
                session.review(str(error))
                session.finish(now, "equipment_interrupted")
                events()
            raise
        finally:
            recording.finish()
            if writer is not None:
                writer.release()
            if window_open:
                cv2.destroyAllWindows()
            if speaker:
                speaker.wait()
            score = "no score (test did not start)" if session.started_at is None else f"{session.count} pull-ups"
            print(f"Result | {score} | {session.elapsed(now):.1f}s | {session.reason or session.phase}"
                  f" | Review: {'; '.join(session.reviews) or 'none'}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--camera", type=int, nargs="?", const=0)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-preview", dest="preview", action="store_false")
    parser.add_argument("--silent", action="store_true")
    args = parser.parse_args(argv)
    if (args.video is None) == (args.camera is None):
        parser.error("Choose a video or --camera")
    if args.camera is not None and (args.camera < 0 or args.output or not args.preview):
        parser.error("Camera requires preview, non-negative index, and no --output")
    if args.record and args.camera is None:
        parser.error("--record is for the camera; use --output for videos")
    if args.output and (args.output.suffix.lower() != ".mp4" or args.output.exists()):
        parser.error("--output must be a new .mp4 file")
    if args.video and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    for model in (args.model, args.face_model):
        if not model.is_file():
            parser.error(f"Model not found: {model}. See README installation instructions.")
    return args


def main():
    try:
        run(parse_args())
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
