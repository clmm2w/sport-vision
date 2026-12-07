"""从立定跳远录像生成可续查的逐跳复核记录。"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

from sport_vision.application.long_jump import analyze_jumps, suggest_landing_contact
from sport_vision.application.long_jump_refinement import refine_landing_contact
from sport_vision.application.long_jump_setup import (
    JumpMeasurement,
    decode_measurement,
    encode_measurement,
    load_jump_setup,
)
from sport_vision.common.local_artifacts import atomic_text_output
from sport_vision.common.paths import CLIENT_DIR, DEFAULT_MODEL
from sport_vision.common.ui_text import put_text
from sport_vision.media.playback import VideoPlayback
from sport_vision.vision.long_jump_alignment import capture_alignment, check_alignment
from sport_vision.vision.long_jump_calibration import MatCalibration, Point


REVIEW_DIRECTORY = CLIENT_DIR / "long-jump-reviews"


@dataclass(frozen=True)
class JumpReviewItem:
    index: int
    takeoff_time: float
    landing_time: float | None
    review_time: float
    suggestion: Point | None
    evidence: str


@dataclass(frozen=True)
class JumpReview:
    video: Path
    directory: Path
    measurement: JumpMeasurement
    items: tuple[JumpReviewItem, ...]


@dataclass(frozen=True)
class ManualContact:
    time: float
    point: Point
    distance_cm: float


def contact_distance(measurement: JumpMeasurement, point: Point) -> float:
    distance, lateral = measurement.project(point)
    if not measurement.start_cm - 0.001 <= distance <= measurement.reference_cm + 0.001:
        raise ValueError("触地点超出所选刻度范围。")
    if not -0.12 <= lateral <= 1.12:
        raise ValueError("触地点超出所选垫面宽度。")
    return max(measurement.start_cm, min(measurement.reference_cm, distance))


def mark_contact(frame: np.ndarray, point: Point, label: str, color) -> np.ndarray:
    image = frame.copy()
    cv2.drawMarker(image, tuple(map(round, point)), color, cv2.MARKER_CROSS, 25, 3)
    put_text(image, label, (24, 56), font_scale=1.5, thickness=3)
    return image


def save_frame(path: Path, frame: np.ndarray) -> None:
    ok, image = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("无法生成关键帧图像。")
    with path.open("xb") as output:
        output.write(image.tobytes())


def _write_json(path: Path, data: dict) -> None:
    with atomic_text_output(path, encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)


def _review_path(review: JumpReview, item: JumpReviewItem) -> Path:
    return review.directory / f"{item.index:02d}-review.json"


def review_status(review: JumpReview, item: JumpReviewItem) -> str:
    return "confirmed" if _review_path(review, item).is_file() else "review"


def read_manual_contact(review: JumpReview, item: JumpReviewItem) -> ManualContact | None:
    try:
        with _review_path(review, item).open(encoding="utf-8") as stream:
            data = json.load(stream)
        point = tuple(data["point"])
        if data["status"] != "confirmed" or len(point) != 2:
            raise ValueError("手点记录无效。")
        contact = ManualContact(data["time"], point, data["distance_cm"])
        if not all(isfinite(value) for value in (contact.time, *point, contact.distance_cm)):
            raise ValueError("手点记录无效。")
        return contact
    except FileNotFoundError:
        return None
    except (KeyError, TypeError, ValueError, UnicodeError) as error:
        raise ValueError(f"第 {item.index} 跳的人工复核记录内容无效。") from error


def manual_review(review: JumpReview, item: JumpReviewItem, time: float, point: Point) -> float:
    """只在老师选点后保存测距，重复提交不会覆盖既有证据。"""
    if item not in review.items or not isfinite(time) or time < 0:
        raise ValueError("复核的跳次或录像时刻无效。")
    if item.evidence == "calibration_changed":
        raise ValueError("此跳的垫面位置有变化，请重新标定后再测距。")
    distance = contact_distance(review.measurement, point)
    try:
        _write_json(
            _review_path(review, item),
            {"status": "confirmed", "time": time, "point": point, "distance_cm": distance},
        )
    except FileExistsError as error:
        raise ValueError("该跳次已有人工复核记录。") from error
    return distance


def load_jump_review(directory: Path) -> JumpReview:
    try:
        with (directory / "session.json").open(encoding="utf-8") as stream:
            data = json.load(stream)
        if data["version"] != 1:
            raise ValueError("不支持此复核记录的版本。")
        items = tuple(
            JumpReviewItem(
                **{**row, "suggestion": tuple(row["suggestion"]) if row["suggestion"] else None}
            )
            for row in data["attempts"]
        )
        for index, item in enumerate(items, start=1):
            times = (item.takeoff_time, item.review_time)
            if item.landing_time is not None:
                times += (item.landing_time,)
            if item.index != index or not all(isfinite(time) and time >= 0 for time in times):
                raise ValueError("跳次或录像时刻无效。")
            if item.suggestion is not None and (
                len(item.suggestion) != 2 or not all(isfinite(value) for value in item.suggestion)
            ):
                raise ValueError("鞋底候选坐标无效。")
        return JumpReview(Path(data["video"]), directory, decode_measurement(data["scale"]), items)
    except (KeyError, TypeError, ValueError, UnicodeError) as error:
        raise ValueError("复核记录内容无效，请检查所选目录。") from error


def _export_attempt(player, attempt, index, directory, background, geometry, measurement, patches):
    takeoff_time, image = player.seek(attempt.takeoff.time)
    save_frame(directory / f"{index:02d}-takeoff.png", image)
    moved = check_alignment(image, patches) == "moved"
    if attempt.landing is None:
        evidence = "calibration_changed" if moved else "landing_not_found"
        return JumpReviewItem(index, takeoff_time, None, takeoff_time, None, evidence)

    landing_time, image = player.seek(attempt.landing.time)
    save_frame(directory / f"{index:02d}-landing.png", image)
    if moved or check_alignment(image, patches) == "moved":
        return JumpReviewItem(
            index, takeoff_time, landing_time, landing_time, None, "calibration_changed"
        )
    refined = refine_landing_contact(player, attempt, background, geometry)
    if refined is None:
        time = landing_time
        point = suggest_landing_contact(attempt, image, background, geometry)
        evidence = "unclear_landing"
        label = "该帧鞋底候选，触地待复核"
    else:
        time, image = player.seek(refined.time)
        point = refined.point
        evidence = "near_foot_only"
        label = "近侧鞋底候选，待人工确认"
        try:
            distance = contact_distance(measurement, point)
        except ValueError:
            pass
        else:
            label = f"近侧鞋底候选 {distance:.1f} 厘米，待人工确认"
    if point is not None:
        save_frame(
            directory / f"{index:02d}-contact-candidate.png",
            mark_contact(image, point, label, (0, 165, 255)),
        )
    return JumpReviewItem(index, takeoff_time, landing_time, time, point, evidence)


def build_jump_review(
    video: Path,
    player: VideoPlayback,
    background: np.ndarray,
    geometry: MatCalibration,
    measurement: JumpMeasurement,
    *,
    output: Path = REVIEW_DIRECTORY,
    model: Path = DEFAULT_MODEL,
    progress: Callable[[float], None] | None = None,
) -> JumpReview:
    """保留粗选帧，复核从逐帧候选开始，所有跳次初始均待人工确认。"""
    attempts = analyze_jumps(
        video,
        geometry,
        model=model,
        progress=None if progress is None else lambda value: progress(0.9 * value),
    )
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="jump-", dir=output))
    patches = capture_alignment(background, geometry) if attempts else ()
    items = []
    for index, attempt in enumerate(attempts, start=1):
        items.append(
            _export_attempt(
                player, attempt, index, directory, background, geometry, measurement, patches
            )
        )
        if progress is not None:
            progress(0.9 + 0.1 * index / len(attempts))

    video = video.resolve()
    _write_json(
        directory / "session.json",
        {
            "version": 1,
            "video": str(video),
            "scale": encode_measurement(measurement),
            "attempts": [asdict(item) for item in items],
        },
    )
    if progress is not None:
        progress(1.0)
    return JumpReview(video, directory, measurement, tuple(items))


def _verified_background(player, setup) -> np.ndarray:
    first = player.next_frame()
    if first is None:
        raise ValueError("录像中没有可解码的视频帧。")
    status = setup.alignment(first[1])
    if status == "aligned":
        return first[1]
    if status == "size_changed":
        raise ValueError("录像尺寸有变化，请重新标定。")
    moved = status == "moved"
    duration = player.metadata["duration"]
    for time in dict.fromkeys((setup.reference_time, 0.5, 1.0, 2.0, 4.0)):
        if not first[0] < time < duration:
            continue
        _, frame = player.seek(time)
        status = setup.alignment(frame)
        if status == "aligned":
            return frame
        moved = moved or status == "moved"
    if moved:
        raise ValueError("垫面位置有变化，请重新标定。")
    raise ValueError("录像的空垫画面无法确认对齐，请选清晰的空垫画面重新标定。")


def review_saved_setup(
    video_path: Path,
    setup_path: Path,
    *,
    progress: Callable[[float], None] | None = None,
    output: Path = REVIEW_DIRECTORY,
    model: Path = DEFAULT_MODEL,
) -> JumpReview:
    setup = load_jump_setup(setup_path)
    with VideoPlayback(video_path) as player:
        return build_jump_review(
            video_path,
            player,
            _verified_background(player, setup),
            setup.geometry,
            setup.measurement,
            output=output,
            model=model,
            progress=progress,
        )
