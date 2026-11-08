"""Count sit-ups from a video file or run a timed camera test."""

import argparse
from contextlib import nullcontext
from math import isfinite
from pathlib import Path
import os
import sys
from time import monotonic

import cv2
import mediapipe as mp
import numpy as np

from camera_feed import CameraFeed
from pose_worker import InferenceCancelled, PoseWorker, PoseWorkerError

from situp_camera import CameraAttempt
from situp_counter import Landmark, SitUpCounter
from situp_region import CameraRegion
from situp_recording import AttemptVideo
from situp_report import SitUpReport
from situp_session import SessionResult
from situp_speech import CameraSpeech, TestSpeech


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "pose_landmarker_full.task"
WINDOW_NAME = "Sit-up demo (Q or Esc to quit)"
CAMERA_WINDOW = "Sit-up camera test"


def create_detector(model: Path, num_poses: int = 1):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=num_poses,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def detect_landmarks(detector, frame, timestamp_ms: int) -> list[Landmark] | None:
    poses = detect_poses(detector, frame, timestamp_ms)
    return poses[0] if poses else None


def detect_poses(detector, frame, timestamp_ms: int) -> list[list[Landmark]]:
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    poses = detector.detect_for_video(image, timestamp_ms).pose_landmarks
    return [
        [
            Landmark(
                point.x * width,
                point.y * height,
                point.visibility if 0 <= point.x < 1 and 0 <= point.y < 1 else 0.0,
            )
            for point in pose
        ]
        for pose in poses
    ]


def open_preview(window: str, frame) -> None:
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    height, width = frame.shape[:2]
    scale = min(1, 1100 / width, 720 / height)
    cv2.resizeWindow(window, round(width * scale), round(height * scale))


def draw_overlay(frame, landmarks, lines: list[str]) -> None:
    height, width = frame.shape[:2]
    scale = max(0.45, min(width, height) / 700)
    thickness = max(1, round(2 * scale))

    points = {
        index: (round(point.x), round(point.y))
        for index, point in enumerate(landmarks or ())
        if point.visibility >= 0.5 and 0 <= point.x < width and 0 <= point.y < height
    }
    for connection in mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS:
        if connection.start in points and connection.end in points:
            cv2.line(frame, points[connection.start], points[connection.end],
                     (65, 220, 120), thickness, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(frame, point, max(2, round(4 * scale)), (0, 205, 255), -1, cv2.LINE_AA)

    for row, line in enumerate(lines, start=1):
        origin = (max(4, round(12 * scale)), round(30 * scale * row))
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (18, 18, 18), thickness + 3, cv2.LINE_AA)
        cv2.putText(frame, line, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), thickness, cv2.LINE_AA)


def process_video(args: argparse.Namespace) -> None:
    if not args.video.is_file():
        raise ValueError(f"Video not found: {args.video}")
    if args.output:
        if args.output.suffix.lower() != ".mp4":
            raise ValueError("Output filename must end in .mp4.")
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}. Choose a new filename.")

    report_path = getattr(args, "report", None)
    if report_path and report_path.exists():
        raise ValueError(f"Report already exists: {report_path}. Choose a new filename.")
    if report_path and report_path.resolve() in {args.video.resolve(), args.output.resolve() if args.output else None}:
        raise ValueError("Report must use a different path from the input and output video.")

    report = SitUpReport(str(args.video))
    capture = cv2.VideoCapture(str(args.video))
    writer = None
    output_reserved = False
    window_open = False
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Video frame rate is unavailable. Re-export the clip as an MP4.")
        frame_duration_ms = max(1, round(1000 / fps))
        ok, frame = capture.read()
        if not ok:
            raise ValueError("No video frames could be decoded.")

        counter = SitUpCounter()
        frames = 0
        last_timestamp_ms = -1
        count = 0
        ambiguous_frames = 0
        obscured_frames = 0
        stopped_early = False
        with create_detector(args.model, num_poses=2) as detector:
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                descriptor = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(descriptor)
                output_reserved = True
                writer = cv2.VideoWriter(
                    str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise ValueError(f"Cannot write output video: {args.output}")
            if args.preview:
                open_preview(WINDOW_NAME, frame)
                window_open = True

            while ok:
                frame_started = monotonic()
                position_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                timestamp_ms = round(position_ms) if isfinite(position_ms) else -1
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = 0 if frames == 0 else last_timestamp_ms + frame_duration_ms
                last_timestamp_ms = timestamp_ms

                poses = detect_poses(detector, frame, timestamp_ms)
                multiple_people = len(poses) > 1
                landmarks = poses[0] if len(poses) == 1 else None
                result = counter.update(landmarks, timestamp_ms)
                report.observe(timestamp_ms, result, people=len(poses))
                if multiple_people:
                    ambiguous_frames += 1
                elif result.phase == "Tracking lost":
                    obscured_frames += 1
                if result.count != count:
                    count = result.count
                    print(f"{timestamp_ms / 1000:7.2f}s  sit-up #{count}", flush=True)
                frames += 1

                if args.preview or writer is not None:
                    feedback = "Keep only the athlete in view" if multiple_people else result.phase
                    lines = [f"Sit-ups: {result.count}    {timestamp_ms / 1000:.1f}s", feedback]
                    if result.torso_angle is not None:
                        lines.append(f"Torso: {result.torso_angle:.0f} deg")
                    if result.elbow_knee_ratio is not None:
                        lines.append(f"Elbow-knee / torso: {result.elbow_knee_ratio:.2f}")
                    draw_overlay(frame, landmarks, lines)
                if writer is not None:
                    writer.write(frame)
                if args.preview:
                    cv2.imshow(WINDOW_NAME, frame)
                    delay_ms = max(1, round(1000 * (1 / fps - (monotonic() - frame_started))))
                    key = cv2.waitKey(delay_ms) & 0xFF
                    if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        stopped_early = True
                        break
                ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if output_reserved and frames == 0:
            args.output.unlink(missing_ok=True)
        if window_open:
            cv2.destroyAllWindows()

    status = "Stopped early" if stopped_early else "Finished"
    print(f"{status} | {frames} frames processed | Total sit-ups: {count}")
    if ambiguous_frames:
        print(f"Needs review | Multiple people detected in {ambiguous_frames} frames.")
    if obscured_frames:
        print(f"Needs review | Required pose landmarks unavailable in {obscured_frames} frames.")
    gaps = report.to_dict()["summary"]["frame_gap_events"]
    if gaps:
        print(f"Needs review | {gaps} frame gaps interrupted pending movements.")
    if report_path:
        report.save(report_path, stopped_early=stopped_early)
        print(f"Review report: {report_path.resolve()}")
    if args.output:
        print(f"Annotated video: {args.output}")


def infer_live(worker, frame, timestamp_ms, window, pending_keys, *, cancel_on_keys=True):
    """Pump window events while an isolated model is processing one capture."""
    def poll():
        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            raise InferenceCancelled(27)
        can_cancel = cancel_on_keys() if callable(cancel_on_keys) else cancel_on_keys
        if can_cancel and key in (27, ord("q"), ord("Q")):
            raise InferenceCancelled(key)
        if key != 255:
            pending_keys.append(key)
    return worker.infer(frame, timestamp_ms, poll=poll)


def camera_overlay(state: SessionResult) -> list[str]:
    if state.phase == "idle":
        return ["Camera preview | R: select test area", "Space: prepare | Q / Esc: quit"]
    if state.phase == "prep":
        return [f"Get ready: {state.remaining_seconds}s", "Lie down with your side toward the camera",
                "Q: end test"]
    if state.phase == "waiting":
        return ["Waiting for one athlete to lie still", "Keep your full movement inside the test area", "Q: cancel"]
    if state.phase == "finished":
        status = "Retake required" if state.end_reason == "retake_required" else ("Needs review" if state.review_reasons else "Test results")
        score = f"Confirmed score: {state.result.count} sit-ups" if state.test_started else "No score - test did not start"
        return [status, score,
                f"End: {state.end_reason} | Time: {state.elapsed_seconds:.1f}s",
                *state.review_reasons, "Space: new test | R: select test area | Q / Esc: quit"]
    minutes, seconds = divmod(state.remaining_seconds, 60)
    return [f"Time left: {minutes:02d}:{seconds:02d}    Sit-ups: {state.result.count}",
            state.result.phase, "Q: end test"]


def process_camera(index: int, model: Path, record: bool = False, silent: bool = False) -> None:
    recording = AttemptVideo(DEFAULT_MODEL.parent.parent / "output" / "recordings" if record else None)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    region = CameraRegion.default(frame)
    session = CameraAttempt(region.hip_zone, region.motion_zone)
    clock_origin = monotonic()
    previous_state = session.snapshot(clock_origin)
    region_hint = ""
    landmarks = None
    last_received = None
    last_timestamp_ms = -1
    window_open = False
    announced = False
    pending_keys = []

    def announce_result(state, speech):
        nonlocal announced
        if state.phase != "finished" or announced:
            return
        announced = True
        count = state.result.count
        review_cue = "请老师复核。" if state.review_reasons else ""
        end_cue = {"equipment_interrupted": "设备中断。", "retake_required": "测试区或人员有变化，请重新测试。",
                   "not_ready": "准备超时。"}.get(state.end_reason, "")
        score_cue = f"本次已确认{count}个仰卧起坐。" if state.test_started else "测试尚未开始，无成绩。"
        if speech:
            speech.event("finish", f"停止。{end_cue}{score_cue}{review_cue}")
        status = "Needs review" if state.review_reasons else "Finished"
        score_text = f"Confirmed score: {count} sit-ups" if state.test_started else "No score - test did not start"
        print(f"{status} | {state.end_reason} | {score_text}", flush=True)
        for reason in state.review_reasons:
            print(f"Needs review | {reason}", flush=True)

    try:
        speech_context = nullcontext() if silent else CameraSpeech()
        with CameraFeed(index, retry=True) as camera, PoseWorker(model, num_poses=4) as detector, speech_context as speech:
            cues = TestSpeech(speech) if speech else None
            try:
                while True:
                    now = monotonic()
                    state = session.snapshot(now, finalize=False)
                    latest = camera.latest
                    latest_at = latest[0] if latest is not None else (last_received or clock_origin)
                    # Allow the device to open, then apply the same live-frame watchdog as a gym station.
                    timeout = 5.0 if last_received is None else 0.75
                    fault = camera.error or ("Camera frame timeout" if now - latest_at > timeout else "")
                    if state.phase != "finished" and not fault and latest is not None and latest[0] != last_received:
                        captured_at, raw = latest
                        last_received = captured_at
                        frame = raw.copy()
                        timestamp_ms = max(last_timestamp_ms + 1, round((captured_at - clock_origin) * 1000))
                        last_timestamp_ms = timestamp_ms
                        if session.deadline is not None and captured_at >= session.deadline:
                            session.update([], captured_at, now)
                            landmarks = None
                        else:
                            if not region.matches(frame):
                                if state.phase in ("prep", "waiting", "running"):
                                    session.review("Camera resolution changed. Select the test area again.")
                                    session.finish("equipment_interrupted", now)
                                region = CameraRegion.default(frame)
                                if state.phase == "idle":
                                    session = CameraAttempt(region.hip_zone, region.motion_zone)
                            if not window_open:
                                open_preview(CAMERA_WINDOW, frame)
                                window_open = True
                                preview = frame.copy()
                                region.draw(preview)
                                draw_overlay(preview, None, ["Loading pose model | Q / Esc: quit"])
                                cv2.imshow(CAMERA_WINDOW, preview)
                            poses = None
                            try:
                                poses = infer_live(detector, frame, timestamp_ms, CAMERA_WINDOW, pending_keys)
                            except InferenceCancelled as stop:
                                pending_keys[:] = [stop.key]
                            except PoseWorkerError as error:
                                fault = str(error)
                            now = monotonic()
                            if poses is not None and now - captured_at > 0.75:
                                poses = None
                                if state.phase == "running":
                                    fault = "Pose processing too slow. Check device load."
                                else:
                                    session.feedback = "Waiting for a fresh model frame"
                            if poses is not None:
                                frame_state = session.update(poses, captured_at, now)
                                landmarks = session.landmarks
                                review_frame = (frame_state.phase == "finished" and frame_state.test_started
                                                and frame_state.end_reason == "retake_required")
                                if record and (frame_state.phase == "running" or review_frame):
                                    annotated = frame.copy()
                                    region.draw(annotated)
                                    draw_overlay(annotated, landmarks, camera_overlay(frame_state) + [session.feedback])
                                    recording.write(annotated, captured_at)
                    if fault and state.phase in ("prep", "waiting", "running"):
                        session.review(fault)
                        session.finish("equipment_interrupted", now)
                    state = session.snapshot(now, finalize=False)
                    if cues:
                        if state.phase == "prep" and (previous_state.phase != "prep" or state.remaining_seconds != previous_state.remaining_seconds):
                            cues.event("prompt", str(state.remaining_seconds))
                        elif state.phase == "running" and previous_state.phase != "running":
                            cues.event("start", "开始")
                        elif state.phase == "running" and state.result.count > previous_state.result.count:
                            cues.event("count", str(state.result.count))
                    if cues:
                        cues.poll()
                    announce_result(state, cues)
                    previous_state = state
                    if state.phase == "finished":
                        recording.finish()
                    display = np.full_like(frame, 24) if state.phase == "finished" else frame.copy()
                    lines = camera_overlay(state)
                    if state.phase != "finished":
                        region.draw(display)
                        if session.feedback:
                            lines.append(session.feedback)
                    if region_hint:
                        lines.append(region_hint)
                    if fault and state.phase == "idle":
                        lines.append(fault + " | Waiting for camera")
                    if state.review_reasons and state.phase == "running":
                        lines.append("Needs review: " + state.review_reasons[-1])
                    if record and state.phase != "finished":
                        lines.append("Video recording enabled")
                    if record and (state.phase == "running" or state.test_started):
                        video_error = recording.error
                        if isinstance(video_error, str) and video_error:
                            lines.append("Video NOT saved: " + video_error)
                        elif state.phase == "finished" and recording.last_saved_path is not None:
                            lines.append("Video saved: " + recording.last_saved_path.name)
                    draw_overlay(display, None if state.phase == "finished" else landmarks, lines)
                    if not window_open:
                        open_preview(CAMERA_WINDOW, display)
                        window_open = True
                    cv2.imshow(CAMERA_WINDOW, display)
                    key = pending_keys.pop(0) if pending_keys else cv2.waitKey(20) & 0xFF
                    if key == 27 or cv2.getWindowProperty(CAMERA_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        session.finish("early_stop", monotonic())
                        announce_result(session.snapshot(monotonic()), cues)
                        break
                    if key in (ord("q"), ord("Q")):
                        if state.phase in ("idle", "finished"):
                            break
                        session.finish("early_stop", monotonic())
                    elif key in (ord("r"), ord("R")) and state.phase in ("idle", "finished") and last_received is not None:
                        try:
                            selection_frame = latest[1].copy() if latest is not None else frame
                            selected = CameraRegion.select(selection_frame)
                        except ValueError as error:
                            region_hint = str(error)
                        else:
                            if selected is not None:
                                recording.finish()
                                region = selected
                                frame = selection_frame.copy()
                                session = CameraAttempt(region.hip_zone, region.motion_zone)
                                landmarks = None
                                region_hint = "Area selected. Space: prepare"
                    elif key == ord(" ") and state.phase in ("idle", "finished") and not fault and latest is not None:
                        session = CameraAttempt(region.hip_zone, region.motion_zone)
                        if session.start(monotonic()):
                            landmarks = None
                            region_hint = ""
                            announced = False
            except (RuntimeError, ValueError, OSError, cv2.error) as error:
                session.review(str(error))
                session.finish("equipment_interrupted", monotonic())
                announce_result(session.snapshot(monotonic()), cues)
                raise
            finally:
                if announced and speech:
                    speech.wait()
    finally:
        recording.finish()
        if window_open:
            cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?", help="Input video of one person, filmed from the side")
    parser.add_argument("--camera", type=int, nargs="?", const=0, metavar="INDEX",
                        help="Run the 60-second live test (default camera index: 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to a Pose Landmarker .task file")
    parser.add_argument("--output", type=Path, help="Save an annotated MP4 to a new file")
    parser.add_argument("--report", type=Path, help="Save video count times and review intervals as a new JSON file")
    parser.add_argument("--silent", action="store_true", help="Disable speech in camera mode")
    parser.add_argument("--record", action="store_true", help="Save each live test as a local MP4")
    parser.add_argument("--no-preview", dest="preview", action="store_false", help="Run without a preview window")
    args = parser.parse_args()
    if (args.video is None) == (args.camera is None):
        parser.error("Choose either a video file or --camera.")
    if args.report and args.camera is not None:
        parser.error("--report is for input videos. Use gym_station.py for stored live scores.")
    if args.silent and args.camera is None:
        parser.error("--silent requires --camera.")
    if args.record and args.camera is None:
        parser.error("--record requires --camera. Use --output for input videos.")
    if args.camera is not None and (args.camera < 0 or args.output or not args.preview):
        parser.error("--camera requires a non-negative index and cannot be used with --output or --no-preview.")
    try:
        if not args.model.is_file():
            raise ValueError(f"Model not found: {args.model}. See the download command in README.md.")
        if args.camera is not None:
            process_camera(args.camera, args.model, args.record, args.silent)
        else:
            process_video(args)
    except (ValueError, RuntimeError, OSError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
