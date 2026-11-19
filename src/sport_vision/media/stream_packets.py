"""Immutable messages shared by one camera connection and its consumers."""

from dataclasses import dataclass, field
from fractions import Fraction
from io import BytesIO
from typing import Any


@dataclass(frozen=True)
class StreamInfo:
    token: str
    template: Any = field(repr=False, compare=False)
    codec: str
    width: int
    height: int
    time_base: Fraction
    rate: Fraction | None
    _template_container: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        # PyAV refuses add_stream_from_template after the source container has
        # closed. Snapshot all codec parameters while the source is still open.
        # This container never encodes or receives packets; its lifetime follows
        # StreamInfo, including queued packets after a disconnect.
        import av

        holder = av.open(BytesIO(), "w", format="mp4")
        try:
            template = holder.add_stream_from_template(self.template, opaque=True)
        except BaseException:
            holder.close()
            raise
        object.__setattr__(self, "template", template)
        object.__setattr__(self, "_template_container", holder)


@dataclass(frozen=True)
class EncodedPacket:
    data: bytes
    pts: int
    dts: int
    time_base: Fraction
    duration: int
    is_keyframe: bool
    received_at: float
    sequence: int
