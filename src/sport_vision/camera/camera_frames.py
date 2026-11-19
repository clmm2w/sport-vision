"""Frame identity shared by preview, scoring and the original recording."""


class CameraFrame(tuple):
    """Tuple-compatible (mapped capture time, pixels), with exact source timing."""

    def __new__(
        cls,
        captured_at,
        image,
        *,
        received_at,
        stream_id,
        sequence,
        source_pts=None,
        time_base=None,
    ):
        value = super().__new__(cls, (captured_at, image))
        value.received_at = received_at
        value.stream_id = stream_id
        value.sequence = sequence
        value.source_pts = source_pts
        value.time_base = time_base
        return value


def received_time(frame, default):
    return getattr(frame, "received_at", frame[0] if frame is not None else default)


def stream_identity(frame):
    return getattr(frame, "stream_id", None)
