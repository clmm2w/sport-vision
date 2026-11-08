"""Operate one calibrated mat and camera at a school gym."""

import argparse
from contextlib import contextmanager, nullcontext
from math import ceil
from pathlib import Path
import re
import sqlite3
import sys
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from camera_feed import CameraFeed, reserve_camera as reserve_device_camera
from gym_calibration import Calibration, calibrate, write_markers
from gym_records import StationRecords, export_csv
from gym_tracking import MAX_SAMPLE_GAP, TargetTracker
from situp_demo import DEFAULT_MODEL, draw_overlay, infer_live, open_preview
from pose_worker import InferenceCancelled, PoseWorker, PoseWorkerError
from situp_recording import AttemptVideo
from situp_region import CameraRegion
from situp_session import SitUpSession
from situp_speech import CameraSpeech, TestSpeech


ROOT = Path(__file__).resolve().parent
TEST_SECONDS = 60
FRAME_TIMEOUT = 0.75
MARKER_GRACE = 0.5
READY_WAIT_SECONDS = 20
RESULT_SECONDS = 8
STATUS_LABELS = {
    "completed": "Completed",
    "review": "Needs review",
    "retake": "Retake required",
    "early_stop": "Ended early",
    "equipment_interrupted": "Equipment interrupted",
    "storage_error": "Result NOT saved",
}
STATUS_SPEECH = {
    "review": "请老师复核。",
    "retake": "请重新测试。",
    "early_stop": "本轮提前结束。",
    "equipment_interrupted": "设备中断，请检查后重测。",
    "storage_error": "成绩保存失败，请老师记录屏幕次数，检查存储后重启机位。",
}


@contextmanager
def reserve_camera(data_dir: Path, index: int):
    # Retain the calibration API while sharing reservations with every runner.
    data_dir.mkdir(parents=True, exist_ok=True)
    with reserve_device_camera(index):
        yield


class GymAttempt:
    def __init__(self, calibration, records, speak, automatic: bool = False) -> None:
        self.tracker = TargetTracker(calibration.hip_zone, calibration.motion_zone)
        self.records = records
        self.speak = speak
        self.automatic = automatic
        self.session = SitUpSession(prep_seconds=0, test_seconds=TEST_SECONDS)
        self.student = ""
        self.prep_until = None
        self.started_at = None
        self.finished_at = None
        self.attempt_id = None
        self.status = ""
        self.reason = ""
        self.feedback = ""
        self.landmarks = None
        self.count = 0
        self.elapsed = 0.0
        self._spoken_second = 0
        self._checkpoint_second = 0
        self._review_reason = ""
        self._last_observed_at = None
        self.saved = False

    def prepare(self, now: float, student_id: str | None = None) -> None:
        if self.status or self.attempt_id or self.prep_until is not None:
            return
        student = student_id or self.student
        if not student and self.automatic:
            student = f"guest-{uuid4().hex[:12]}"
        if not student:
            return
        self.student = student
        self.tracker.reset()
        self.prep_until = now + 5
        self._spoken_second = 5
        self.speak("请在垫子上躺好。五。" if self.automatic else "5")

    def result_expired(self, now: float) -> bool:
        return (self.status != "storage_error" and self.automatic and self.finished_at is not None
                and now >= self.finished_at + RESULT_SECONDS)

    def observe(self, poses, captured_at: float, now: float, marker_issue: str) -> None:
        if self.status:
            return
        # A buffered frame captured during the countdown must never score.
        if self.started_at is not None and captured_at < self.started_at:
            return
        if self.started_at is not None and captured_at >= self.started_at + TEST_SECONDS:
            deadline = self.started_at + TEST_SECONDS
            if deadline - self._last_observed_at > MAX_SAMPLE_GAP:
                self._review_reason = self._review_reason or "Camera coverage lost near the deadline."
            self.complete(now)
            return

        target = None
        if marker_issue:
            if self.started_at is None:
                self.tracker.reset()
        else:
            target = self.tracker.observe(poses, captured_at)
        self.landmarks = target.landmarks if target else None
        self.feedback = marker_issue or (target.reason if target else "")

        if self.prep_until is not None:
            if now < self.prep_until:
                second = ceil(self.prep_until - now)
                if second != self._spoken_second:
                    self._spoken_second = second
                    self.speak(str(second))
                return
            if self.automatic and now >= self.prep_until + READY_WAIT_SECONDS:
                self.prep_until = None
                self.student = ""
                self.feedback = "Ready check timed out. Press Space to try again."
                self.speak("等待超时，请按空格重试。")
                return
            if not (now - captured_at <= 0.25 and target and target.ready
                    and target.landmarks and self.tracker.lock()):
                self.feedback = self.feedback or "Lie down and keep the test area clear."
                if self.automatic:
                    if self._spoken_second != 0:
                        self._spoken_second = 0
                        self.speak("请清空测试区。躺稳后自动开始。")
                    return
                self.prep_until = None
                self.speak("请调整姿势或清空测试区，然后重新开始。")
                return
            self.prep_until = None
            try:
                self.attempt_id = self.records.start(self.student)
            except (sqlite3.Error, OSError) as error:
                self.status = "storage_error"
                self.reason = f"Cannot start a stored attempt: {error}"
                self.finished_at = now
                self.speak("测试未开始，无成绩。" + STATUS_SPEECH["storage_error"])
                print(f"Result NOT saved | {self.student} | {self.reason}", file=sys.stderr, flush=True)
                return
            self.session.start_ready(now, target.landmarks)
            self.started_at = now
            self._last_observed_at = captured_at
            self.speak("开始")
            return

        if self.started_at is None:
            return
        if target and target.retake:
            self.finish("retake", self.feedback, now)
            return
        result = self.session.update(self.landmarks, captured_at).result
        self._last_observed_at = captured_at
        if result.issue or self.landmarks is None:
            self._review_reason = self._review_reason or result.issue or self.feedback or "Pose was interrupted."
        self.feedback = self.feedback or result.phase
        self.elapsed = captured_at - self.started_at
        changed = result.count != self.count
        # Update the confirmed in-memory score before any fallible disk write.
        self.count = result.count
        if changed or int(self.elapsed) != self._checkpoint_second:
            try:
                self.records.checkpoint(self.attempt_id, self.count, self.elapsed)
            except (sqlite3.Error, OSError) as error:
                self.finish("equipment_interrupted", f"Score checkpoint failed: {error}", now)
                return
            self._checkpoint_second = int(self.elapsed)
        if changed and now < self.started_at + TEST_SECONDS:
            self.speak(str(self.count))

    def complete(self, now: float) -> None:
        status = "review" if self._review_reason else "completed"
        self.finish(status, self._review_reason, now)

    def finish(self, status: str, reason: str, now: float) -> None:
        if self.status or not (self.prep_until is not None or self.attempt_id is not None):
            return
        if self.started_at is not None:
            self.elapsed = min(TEST_SECONDS, max(0, now - self.started_at))
        # Never create a zero-score attempt just because preparation was cancelled.
        if self.attempt_id is not None:
            try:
                self.records.finish(self.attempt_id, self.count, self.elapsed, status, reason)
                self.saved = True
            except (sqlite3.Error, OSError) as error:
                status = "storage_error"
                reason = f"Confirmed count {self.count}; result NOT saved: {error}. {reason}"
        self.status, self.reason = status, reason
        self.finished_at = now
        self.prep_until = None
        self.session.finish()
        score = f"已确认{self.count}次。" if self.started_at is not None else "测试尚未开始，无成绩。"
        self.speak(f"停止。{score}{STATUS_SPEECH.get(status, '')}")
        printed_score = f"{self.count} sit-ups" if self.started_at is not None else "No score - test did not start"
        print(f"{self.student} | {STATUS_LABELS[status]} | {printed_score} | {reason}", flush=True)

    def lines(self, now: float) -> list[str]:
        if self.status:
            return [
                f"Student: {self.student} | {STATUS_LABELS[self.status]}",
                (f"Confirmed sit-ups: {self.count} | Time: {self.elapsed:.1f}s"
                 if self.started_at is not None else "No score - test did not start"),
                ("Result saved" if self.saved else "Result NOT saved") if self.started_at is not None else "",
                self.reason,
                ("Check storage and restart station | Q / Esc: quit" if self.status == "storage_error"
                 else "Returns to standby automatically | R: test area" if self.automatic else "Space: next student | Q / Esc: quit"),
            ]
        if self.prep_until is not None:
            if self.automatic and now >= self.prep_until:
                return ["Waiting for one athlete to lie still", self.feedback, "Q: end test"]
            return [f"Get ready: {max(0, ceil(self.prep_until - now))}s", self.feedback, "Q: end test"]
        if self.started_at is not None:
            remaining = max(0, ceil(self.started_at + TEST_SECONDS - now))
            return [f"Time left: {remaining}s | Sit-ups: {self.count}", self.feedback, "Q: end test"]
        if self.automatic:
            return ["Self-service | Space: start | R: test area | Q: quit", self.feedback]
        return [f"Student: {self.student or '(press I to enter ID)'}", self.feedback,
                "I: student ID | Space: prepare | Q: quit"]


def run_station(station_id, calibration, records, model, silent, record=False, *, auto_camera=None) -> None:
    automatic = auto_camera is not None
    camera_index = auto_camera if automatic else calibration.camera_index
    window = f"Gym sit-ups | {station_id}"
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    open_preview(window, image)
    typed = None
    marker_issue = ""
    marker_missing_since = None
    calibration_fault = ""
    last_frame = None
    last_timestamp_ms = -1
    clock_origin = monotonic()
    recording = AttemptVideo(records.path.parent / "recordings" if record else None)
    pending_keys = []
    with CameraFeed(camera_index, retry=automatic) as camera:
        speech_context = nullcontext() if silent else CameraSpeech()
        with PoseWorker(model, num_poses=4) as detector, speech_context as speech:
            cues = TestSpeech(speech) if speech else None
            attempt = None
            def speak(text):
                if cues is None:
                    return
                if text == "开始":
                    kind = "start"
                elif text.startswith("停止") or text.startswith("测试未开始"):
                    kind = "finish"
                elif text.isdigit() and attempt is not None and attempt.started_at is not None:
                    kind = "count"
                else:
                    kind = "prompt"
                cues.event(kind, text)
            attempt = GymAttempt(calibration, records, speak) if calibration is not None else None
            try:
                while True:
                    now = monotonic()
                    latest = camera.latest
                    new_test_frame = None
                    last_received = latest[0] if latest else clock_origin
                    device_issue = camera.error
                    if not device_issue and now - last_received > FRAME_TIMEOUT:
                        device_issue = ("Camera frame timeout. Waiting for live video." if automatic
                                        else "Camera frame timeout. Check the connection and restart.")
                    if attempt is None:
                        if latest is None or device_issue:
                            display = image.copy()
                            draw_overlay(display, None, [device_issue or "Waiting for camera", "Q / Esc: quit"])
                            cv2.imshow(window, display)
                            key = cv2.waitKey(20) & 0xFF
                            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                                break
                            continue
                        calibration = Calibration.fixed_view(camera_index, latest[1])
                        attempt = GymAttempt(calibration, records, speak, automatic=True)
                    if attempt.result_expired(now):
                        attempt = GymAttempt(calibration, records, speak, automatic=True)
                        last_frame = None
                    if not attempt.status and latest is not None and latest is not last_frame and not device_issue:
                        last_frame = latest
                        captured_at, image = latest
                        if attempt.started_at is not None and captured_at >= attempt.started_at + TEST_SECONDS:
                            attempt.observe([], captured_at, now, "")
                        else:
                            if automatic and image.shape[1::-1] != calibration.frame_size:
                                attempt.finish("equipment_interrupted", "Camera resolution changed.", now)
                                calibration = Calibration.fixed_view(camera_index, image)
                                if not attempt.status:
                                    attempt = GymAttempt(calibration, records, speak, automatic=True)
                                continue
                            marker_issue = calibration.check(image) or ""
                            if marker_issue:
                                if marker_missing_since is None:
                                    marker_missing_since = captured_at
                                if captured_at - marker_missing_since >= MARKER_GRACE:
                                    if "missing" not in marker_issue.lower():
                                        calibration_fault = marker_issue
                                    device_issue = calibration_fault or marker_issue
                            else:
                                marker_missing_since = None
                            if not (device_issue or calibration_fault):
                                timestamp_ms = max(last_timestamp_ms + 1, round((captured_at - clock_origin) * 1000))
                                last_timestamp_ms = timestamp_ms
                                poses = [] if marker_issue else None
                                if not marker_issue:
                                    try:
                                        poses = infer_live(detector, image, timestamp_ms, window, pending_keys,
                                                           cancel_on_keys=lambda: (
                                                               typed is None and not (
                                                                   not automatic and not attempt.status
                                                                   and attempt.prep_until is None and attempt.attempt_id is None
                                                                   and any(key in (ord("i"), ord("I")) for key in pending_keys)
                                                               )
                                                           ))
                                    except InferenceCancelled as stop:
                                        pending_keys[:] = [stop.key]
                                    except PoseWorkerError as error:
                                        device_issue = str(error)
                                now = monotonic()
                                if poses is not None and now - captured_at > FRAME_TIMEOUT:
                                    poses = None
                                    if attempt.started_at is not None:
                                        device_issue = "Pose processing too slow. Check this station's load."
                                    else:
                                        attempt.feedback = "Waiting for a fresh model frame"
                                if poses is not None:
                                    attempt.observe(poses, captured_at, now, marker_issue)
                                    if (attempt.started_at is not None
                                            and attempt.started_at <= captured_at < attempt.started_at + TEST_SECONDS):
                                        new_test_frame = captured_at

                    fault = calibration_fault or device_issue
                    if fault and not attempt.status:
                        attempt.finish("equipment_interrupted", fault, now)
                        attempt.feedback = fault

                    if cues:
                        cues.poll()
                    if attempt.status:
                        display = np.full_like(image, 24)
                    else:
                        display = image.copy()
                        calibration.draw(display)
                    lines = attempt.lines(now) if typed is None else [
                        f"Student ID: {typed}_", "Enter: confirm | Esc: cancel",
                    ]
                    if record and not attempt.status:
                        lines.append("Video recording enabled")
                    draw_overlay(display, None if attempt.status else attempt.landmarks, lines)
                    if new_test_frame is not None:
                        if record and attempt.status:
                            final_frame = image.copy()
                            calibration.draw(final_frame)
                            draw_overlay(final_frame, attempt.landmarks, attempt.lines(now))
                            recording.write(final_frame, new_test_frame, f"attempt-{attempt.attempt_id}")
                        else:
                            recording.write(display, new_test_frame, f"attempt-{attempt.attempt_id}")
                    if attempt.status:
                        recording.finish()
                    if record and (attempt.started_at is not None or attempt.status):
                        video_error = recording.error
                        if isinstance(video_error, str) and video_error:
                            draw_overlay(display, None, lines + ["Video NOT saved: " + video_error])
                        elif attempt.status and recording.last_saved_path is not None:
                            draw_overlay(display, None, lines + ["Video saved: " + recording.last_saved_path.name])
                    cv2.imshow(window, display)
                    key = pending_keys.pop(0) if pending_keys else cv2.waitKey(20 if attempt.status else 5) & 0xFF
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if typed is not None:
                        if key in (10, 13) and typed:
                            attempt.student, typed = typed, None
                        elif key == 27:
                            typed = None
                        elif key in (8, 127):
                            typed = typed[:-1]
                        elif key < 128 and len(typed) < 24 and re.fullmatch(r"[A-Za-z0-9_-]", chr(key)):
                            typed += chr(key)
                        continue
                    if key == 27:
                        break
                    if key in (ord("q"), ord("Q")):
                        if attempt.status or not (attempt.prep_until or attempt.attempt_id):
                            break
                        attempt.finish("early_stop", "Stopped by operator.", monotonic())
                    elif (key in (ord("r"), ord("R")) and automatic and attempt.status != "storage_error"
                          and (attempt.status or (attempt.prep_until is None and attempt.started_at is None))
                          and latest is not None):
                        try:
                            selected = CameraRegion.select(latest[1])
                        except ValueError as error:
                            attempt.feedback = str(error)
                        else:
                            if selected is not None:
                                recording.finish()
                                calibration = Calibration(camera_index, selected.frame_size, selected.hip_zone,
                                                          selected.motion_zone, None)
                                attempt = GymAttempt(calibration, records, speak, automatic=True)
                                attempt.feedback = "Area selected. Space: prepare"
                                last_frame = None
                    elif key == ord(" "):
                        if attempt.status == "storage_error":
                            continue
                        if attempt.status and not automatic:
                            attempt = GymAttempt(calibration, records, speak)
                            last_frame = None
                        elif not (marker_issue or fault) and last_frame is not None:
                            attempt.prepare(monotonic())
                    elif (not automatic and key in (ord("i"), ord("I"))
                          and not (attempt.status or attempt.prep_until or attempt.attempt_id)):
                        typed = attempt.student
            finally:
                try:
                    if attempt is not None:
                        attempt.finish("equipment_interrupted", "Station closed before the test finished.", monotonic())
                finally:
                    recording.finish()
                    if speech:
                        speech.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "gym-data")
    commands = parser.add_subparsers(dest="command", required=True)
    markers = commands.add_parser("markers", help="Generate a printable page with both calibration markers")
    markers.add_argument("output", type=Path)
    markers.add_argument("--ids", type=int, nargs=2, default=(0, 1), metavar=("FIRST", "SECOND"),
                         help="Unique marker pair for this station (two different IDs, 0-49)")
    setup = commands.add_parser("calibrate", help="Calibrate one mat and its fixed camera")
    setup.add_argument("station")
    setup.add_argument("--camera", type=int, default=0)
    setup.add_argument("--ids", type=int, nargs=2, default=(0, 1), metavar=("FIRST", "SECOND"))
    run = commands.add_parser("run", help="Operate a gym test station")
    run.add_argument("station")
    run.add_argument("--auto", action="store_true", help="Use a fixed camera view with self-service testing")
    run.add_argument("--camera", type=int, help="Camera index in self-service mode (default: 0)")
    run.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    run.add_argument("--silent", action="store_true", help="Use on-screen cues only")
    run.add_argument("--record", action="store_true", help="Save each live test as a local MP4")
    export = commands.add_parser("export", help="Export local attempts to CSV")
    export.add_argument("station")
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command != "markers" and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,23}", args.station):
        parser.error("Station ID must be 1-24 ASCII letters, digits, underscores or hyphens.")
    if args.command == "run" and args.camera is not None and (not args.auto or args.camera < 0):
        parser.error("Use a non-negative --camera index with run --auto.")
    try:
        if args.command == "markers":
            write_markers(args.output, args.ids)
        else:
            config = args.data_dir / args.station / "calibration.json"
            database = config.with_name("attempts.sqlite3")
            if args.command == "export":
                export_csv(database, args.output)
            elif args.command == "calibrate":
                if args.camera < 0:
                    parser.error("Camera index must be non-negative.")
                with reserve_camera(args.data_dir, args.camera):
                    calibrate(args.camera, config, args.ids)
            else:
                if not args.model.is_file():
                    raise ValueError(f"Model not found: {args.model}. See README.md.")
                auto_camera = (args.camera if args.camera is not None else 0) if args.auto else None
                calibration = None if args.auto else Calibration.load(config)
                camera_index = auto_camera if args.auto else calibration.camera_index
                with StationRecords(database, args.station) as records:
                    try:
                        run_station(
                            args.station, calibration, records, args.model, args.silent, args.record,
                            auto_camera=auto_camera,
                        )
                    finally:
                        cv2.destroyAllWindows()
    except (ValueError, RuntimeError, OSError, sqlite3.Error, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
