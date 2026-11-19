"""使用本机人工标注清单，从原始录像重新推理并验证每一次起落。"""

from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import monotonic

import av
from av.codec.hwaccel import HWAccel

from sport_vision.application.situp_validation import ReplaySample, check_cycles, replay_samples
from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.common.ui_text import ChineseArgumentParser
from sport_vision.exercises.situp_basic import BasicMotionCounter
from sport_vision.vision.single_pose import (
    DETECTOR_FILE,
    LANDMARK_FILE,
    SITUP_POSE_LIMIT,
    DirectMLPose,
)


MODELS_DIR = DEFAULT_MODEL.parent


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="本机人工标注 JSON 清单")
    parser.add_argument("--report", required=True, type=Path, help="新的验证 JSON 报告路径")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("验证报告已存在，请指定新的文件名。")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rules = BasicMotionCounter()
    report = dict(
        low_hold_ms=rules.hold_ms,
        up_hold_ms=rules.up_hold_ms,
        models={name: sha256(MODELS_DIR / name) for name in (DETECTOR_FILE, LANDMARK_FILE)},
        lanes=[],
    )
    for row in manifest["attempts"]:
        started = monotonic()
        video_path = Path(row["video_path"])
        timeline_path = video_path.with_suffix(".timeline.jsonl")
        video_hash, timeline_hash = sha256(video_path), sha256(timeline_path)
        timeline = [
            json.loads(line) for line in timeline_path.read_text(encoding="utf-8").splitlines()
        ]
        request = next(event for event in timeline if event["type"] == "request")
        start_at = (
            request["requested_at"]
            + (
                datetime.fromisoformat(row["started_at"])
                - datetime.fromisoformat(request["wall_time"])
            ).total_seconds()
        )
        observations = {
            round(event["video_pts_seconds"] * 1000): event
            for event in timeline
            if event["type"] == "observation" and event.get("video_pts_seconds") is not None
        }
        model = DirectMLPose(MODELS_DIR)
        used = set()

        def samples(detector):
            # Decode the complete original file, including preparation and the
            # post-motion rest. Match the live observation PTS, never infer at
            # a denser cadence just to improve the regression result.
            with av.open(
                str(video_path),
                hwaccel=HWAccel("cuda", device="0", allow_software_fallback=True),
            ) as video:
                stream = video.streams.video[0]
                stream.codec_context.thread_count = 1
                for frame in video.decode(stream):
                    ms = round(float(frame.pts * frame.time_base) * 1000)
                    event = observations.get(ms)
                    if event is None:
                        continue
                    used.add(ms)
                    width, height = frame.width, frame.height
                    scale = min(1.0, 960 / max(width, height))
                    image = frame.reformat(
                        width=round(width * scale),
                        height=round(height * scale),
                        format="bgr24",
                        interpolation="FAST_BILINEAR",
                        threads=1,
                    ).to_ndarray()
                    yield ReplaySample(
                        event["captured_at"],
                        event["observed_at"],
                        event["video_pts_seconds"],
                        detector.detect_candidates(
                            image, ms, limit=SITUP_POSE_LIMIT, track_candidates=True
                        ),
                    )

        count, changes = replay_samples(samples(model), start_at)
        result = check_cycles(changes, row["cycle_windows"], count)
        missing_observations = sorted(set(observations) - used)
        result.update(
            station_id=row["station_id"],
            video_path=str(video_path),
            video_sha256=video_hash,
            timeline_sha256=timeline_hash,
            observations=len(used),
            unmatched_observation_pts_ms=missing_observations,
            inference_backend=model.backend,
            count_events=[asdict(event) for event in changes],
            seconds=round(monotonic() - started, 3),
        )
        # Do not accept a partial decode or silently omit observations.
        result["passed"] = result["passed"] and not missing_observations
        report["lanes"].append(result)
        print(
            f"{row['station_id']}号机位：{count}/{result['expected_count']} 次；"
            f"漏计 {result['missing_cycles']}；重复 {result['repeated_cycles']}；"
            f"窗口外 {result['outside_cycles']}",
            flush=True,
        )
        del model
    report["passed"] = bool(report["lanes"]) and all(row["passed"] for row in report["lanes"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
