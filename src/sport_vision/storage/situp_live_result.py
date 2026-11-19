"""Local single-camera attempt journal, separate from the formal results database."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from uuid import uuid4

from sport_vision.common.local_artifacts import atomic_text_output
from sport_vision.exercises.situp_session import SessionResult


def save_camera_result(
    directory: Path,
    state: SessionResult,
    *,
    feedback: str,
    review_mode: bool,
    basic_mode: bool = False,
    video_path: Path | None = None,
    video_error: str = "",
) -> Path:
    """Atomically save one attempt, including a failure to become ready.

    This single-camera journal is not a formal database result. Review mode
    stores observations only; an attempt that never started has no score.
    Recording failures are independent of scoring. Publication errors propagate
    so the caller can report that the attempt could not be saved.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    recorded_at = datetime.now(timezone(timedelta(hours=8)))
    path = directory / (f"camera-result-{recorded_at:%Y%m%d-%H%M%S-%f}-{uuid4().hex}.json")
    observed_count = state.result.count if state.test_started else None
    payload = {
        "schema_version": 1,
        "recorded_at": recorded_at.isoformat(),
        "mode": "review" if review_mode else ("basic" if basic_mode else "strict"),
        "test_started": state.test_started,
        "score": None if review_mode else observed_count,
        "observed_repetitions": observed_count,
        "needs_review": review_mode or bool(state.review_reasons),
        "end_reason": state.end_reason,
        "elapsed_seconds": state.elapsed_seconds,
        "count_phase": state.result.phase,
        "feedback": feedback,
        "review_reasons": list(state.review_reasons),
        "recording_path": None if video_path is None else str(video_path),
        "recording_error": video_error,
    }
    with atomic_text_output(path, encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return path
