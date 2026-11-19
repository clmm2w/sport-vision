"""Keep fresh camera images flowing while a pose request is in flight."""

from collections import deque

import cv2
from sport_vision.exercises.situp_counter import Landmark


def render_preview(raw, draw, lines, landmarks=None, max_edge=1280):
    """Render at window resolution; leave source pixels and scoring coordinates intact."""
    height, width = raw.shape[:2]
    scale = min(1, max_edge / max(height, width))
    if scale < 1:
        display = cv2.resize(
            raw, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
        if landmarks is not None:
            sx, sy = display.shape[1] / width, display.shape[0] / height
            landmarks = [Landmark(p.x * sx, p.y * sy, p.visibility) for p in landmarks]
    else:
        display = raw.copy()
    draw(display, landmarks, lines)
    return display


class LivePreview:
    def __init__(
        self,
        camera,
        window,
        captured_at,
        shape,
        draw,
        lines,
        *,
        recording=None,
        deadline=None,
        label="situps",
    ):
        self.camera = camera
        self.window = window
        self.last_at = captured_at
        self.shape = shape
        self.draw = draw
        self.lines = list(lines)
        self.recording = recording
        self.deadline = deadline
        self.label = label
        # Keep just the latest image; send video frames to the encoder immediately.
        self.frames = deque(maxlen=1)

    def poll(self):
        packet = self.camera.latest
        if packet is None or self.camera.error:
            return
        timestamp, raw = packet
        if timestamp <= self.last_at or raw.shape != self.shape:
            return
        self.last_at = timestamp
        self.frames.append(packet)
        annotated_recording = (
            self.recording is not None
            and getattr(self.recording, "raw_stream", False) is not True
            and (self.deadline is None or timestamp < self.deadline)
        )
        if annotated_recording:
            display = raw.copy()
            self.draw(display, None, self.lines)
            self.recording.write(display, timestamp, self.label)
        else:
            display = render_preview(raw, self.draw, self.lines)
        cv2.imshow(self.window, display)

    def display(self, lines, *, full_resolution=False):
        raw = self.frames[-1][1]
        return render_preview(
            raw, self.draw, lines, max_edge=max(raw.shape[:2]) if full_resolution else 1280
        )
