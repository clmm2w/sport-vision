"""Conservative frontal pull-up observations from pose, face and actual image edges."""

from dataclasses import dataclass
from math import acos, degrees, hypot, isfinite

import cv2
import mediapipe as mp
import numpy as np

from pullup_session import Hold, Observation, PullUpConfig
from situp_counter import Landmark
from situp_demo import create_detector, detect_poses


FEET = (27, 28, 29, 30, 31, 32)


@dataclass(frozen=True)
class BarLine:
    x1: float
    y1: float
    x2: float
    y2: float

    def y(self, x):
        return self.y1 + (self.y2 - self.y1) * (x - self.x1) / (self.x2 - self.x1)

    def distance(self, point):
        slope = (self.y2 - self.y1) / (self.x2 - self.x1)
        return abs(point.y - self.y(point.x)) / hypot(1, slope)


def visible(points, indices, minimum=0.6):
    return len(points) > max(indices) and all(
        points[i].visibility >= minimum and all(isfinite(v) for v in (points[i].x, points[i].y, points[i].visibility))
        for i in indices
    )


def angle(a, b, c):
    u, v = (a.x - b.x, a.y - b.y), (c.x - b.x, c.y - b.y)
    length = hypot(*u) * hypot(*v)
    return 0.0 if length < 1 else degrees(acos(max(-1, min(1, (u[0] * v[0] + u[1] * v[1]) / length))))


def scale_of(p):
    return hypot(p[11].x - p[12].x, p[11].y - p[12].y)


def palm_points(p, scale, minimum=0.6):
    if not visible(p, (17, 18, 19, 20), minimum):
        return None
    hands = tuple(Landmark((p[i].x + p[j].x) / 2, (p[i].y + p[j].y) / 2, 1.0)
                  for i, j in ((17, 19), (18, 20)))
    return hands if all(hypot(h.x - p[w].x, h.y - p[w].y) <= scale * 0.5
                        for h, w in zip(hands, (15, 16))) else None


def image_lines(frame, scale):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(20, round(scale * 0.3)),
                            minLineLength=max(30, scale * 0.6), maxLineGap=max(8, scale * 0.15))
    lines = []
    for raw in (() if found is None else found[:, 0]):
        x1, y1, x2, y2 = map(float, raw)
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if x2 - x1 >= scale * 0.6 and abs(y2 - y1) <= (x2 - x1) * 0.18:
            lines.append(BarLine(x1, y1, x2, y2))
    return lines


def choose_bar(lines, pose, scale):
    """Select a unique near-wrist bar from connected, near-collinear image edges."""
    if not visible(pose, (15, 16)):
        return None
    wrists = [pose[15], pose[16]]
    cx = (pose[11].x + pose[12].x) / 2
    shoulder_y = min(pose[11].y, pose[12].y)

    def spans_wrists(lo, hi):
        return (hi - lo >= scale * 1.2 and lo <= cx <= hi
                and all(lo - scale * 0.15 <= w.x <= hi + scale * 0.15 for w in wrists))

    fragments = [line for line in lines if line.x2 - line.x1 >= scale * 0.6
                 and line.y(cx) < shoulder_y - scale * 0.2
                 and min(line.distance(w) for w in wrists) <= scale * 1.5]
    complete = [line for line in fragments if spans_wrists(line.x1, line.x2)]
    # Prefer an uninterrupted observation when one is available.
    tolerance = scale * (0.08 if complete else 0.12)
    groups = []
    for line in sorted(complete or fragments, key=lambda b: b.y(cx)):
        group = next((g for g in groups if abs(g[0].y(cx) - line.y(cx)) < tolerance
                      and abs((g[0].y2-g[0].y1)/(g[0].x2-g[0].x1) - (line.y2-line.y1)/(line.x2-line.x1)) < 0.05), None)
        if group is None:
            groups.append([line])
        else:
            group.append(line)
    candidates = []
    for group in groups:
        connected = []
        for line in sorted(group, key=lambda b: b.x1):
            if not connected or line.x1 - connected[-1][1] > scale * 0.45:
                connected.append((line.x1, line.x2, line))
            else:
                lo, hi, upper = connected[-1]
                if line.y(cx) < upper.y(cx):
                    upper = line
                connected[-1] = (lo, max(hi, line.x2), upper)
        for lo, hi, upper in connected:
            if spans_wrists(lo, hi):
                candidates.append(BarLine(lo, upper.y(lo), hi, upper.y(hi)))
    if len(candidates) > 1:
        hands = palm_points(pose, scale)
        if hands is not None:
            # Prefer a uniquely supported grip over distant horizontal lines.
            candidates = [bar for bar in candidates if all(bar.distance(hand) <= scale * 0.15 for hand in hands)]
    return candidates[0] if len(candidates) == 1 else None


class BarTracker:
    def __init__(self, config):
        self.config = config
        self.line = self.candidate = None
        self.stable = Hold()
        self.last_seen = None
        self.failed = False

    def update(self, lines, pose, scale, now):
        if self.failed:
            return None
        if self.line is not None:
            for line in lines:
                lo, hi = max(line.x1, self.line.x1), min(line.x2, self.line.x2)
                if hi - lo >= scale * 0.6 and all(
                    abs(line.y(x) - self.line.y(x)) <= scale * 0.07 for x in (lo, hi)
                ):
                    self.last_seen = now
                    break
            if self.last_seen is not None and now - self.last_seen <= self.config.bar_grace_seconds:
                return self.line
            self.failed = True  # Never silently relocate a locked bar mid-attempt.
            return None
        chosen = choose_bar(lines, pose, scale)
        if chosen is None:
            self.candidate = None
            self.stable.reset()
            return None
        same = self.candidate is not None and max(
            abs(chosen.y(x) - self.candidate.y(x)) for x in (chosen.x1, chosen.x2)
        ) <= scale * 0.05
        if not same:
            self.stable.reset()
        self.candidate = chosen
        if self.stable.check(True, now, self.config.bar_stable_seconds):
            self.line = chosen
            self.last_seen = now
        return self.line


class CameraMotion:
    """Compare background features against the locked view, excluding the athlete."""
    def __init__(self):
        self.reference = None
        self.points = None

    def moved(self, frame, pose, scale):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.reference is None:
            mask = np.full(gray.shape, 255, np.uint8)
            seen = [p for p in pose if p.visibility >= 0.6]
            if seen:
                x1 = max(0, int(min(p.x for p in seen) - scale * 0.5))
                x2 = min(gray.shape[1], int(max(p.x for p in seen) + scale * 0.5))
                y1 = max(0, int(min(p.y for p in seen) - scale * 0.5))
                y2 = min(gray.shape[0], int(max(p.y for p in seen) + scale * 0.5))
                mask[y1:y2, x1:x2] = 0
            self.reference = gray
            self.points = cv2.goodFeaturesToTrack(gray, 150, 0.02, 12, mask=mask)
            return False
        if gray.shape != self.reference.shape:
            return True
        if self.points is None or len(self.points) < 12:
            return False  # Bar evidence still has to pass independently.
        current, status, _ = cv2.calcOpticalFlowPyrLK(self.reference, gray, self.points, None)
        if current is None or status is None:
            return False
        good = status.ravel() == 1
        if sum(good) < 12:
            return False
        matrix, inliers = cv2.estimateAffinePartial2D(self.points[good], current[good], method=cv2.RANSAC)
        if matrix is None or inliers is None or sum(inliers.ravel()) < 12:
            return False
        zoom = hypot(matrix[0, 0], matrix[1, 0])
        return (hypot(matrix[0, 2], matrix[1, 2]) > scale * 0.12
                or abs(matrix[1, 0]) > 0.035 or not 0.95 < zoom < 1.05)


class PullUpVision:
    def __init__(self, pose_model, face_model, config=None):
        self.config = config or PullUpConfig()
        self.pose_detector = create_detector(pose_model, num_poses=3)
        try:
            self.face_detector = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model)),
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=2,
                    min_face_detection_confidence=0.6,
                    min_face_presence_confidence=0.6,
                    min_tracking_confidence=0.6,
                )
            )
        except Exception:
            self.pose_detector.close()
            raise
        self.reset()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.pose_detector.close()
        self.face_detector.close()

    def reset(self):
        self.bar = BarTracker(self.config)
        self.camera_motion = CameraMotion()
        self.landmarks = None
        self.chin = None
        self.anchor = None
        self.region = None
        self.last_seen = None
        self.identity_lost = False
        self.support = None
        self.support_hold = Hold()
        self.last_time = None

    def _face(self, frame, p, timestamp_ms, scale):
        height, width = frame.shape[:2]
        result = self.face_detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
            timestamp_ms,
        )
        matches = []
        for face in result.face_landmarks:
            nose = face[1]
            if not visible(p, (0,)) or hypot(nose.x * width - p[0].x, nose.y * height - p[0].y) > scale * 0.35:
                continue
            if abs(face[234].x - face[454].x) * width < 25:
                continue
            chin = face[152]
            if 0 < chin.x < 1 and 0 < chin.y < 1:
                matches.append((chin.x * width, chin.y * height))
        return matches[0] if len(matches) == 1 else None

    def observe(self, frame, timestamp_ms, now, *, running=False):
        cfg = self.config
        self.chin = None
        self.landmarks = None
        gap = self.last_time is not None and now - self.last_time > cfg.max_gap
        self.last_time = now
        if gap:
            self.support_hold.reset()
            self.bar.stable.reset()
        poses = detect_poses(self.pose_detector, frame, timestamp_ms)
        # Before the bar is locked there is no reliable way to select a station.
        # Afterwards, include partial people touching its lane in the ambiguity check.
        if self.region is not None:
            lo, hi = self.region
            poses = [p for p in poses if any(point.visibility >= cfg.visibility and lo <= point.x <= hi for point in p)]
        occupied = bool(poses)
        lost = running and self.last_seen is not None and now - self.last_seen > cfg.identity_gap
        if len(poses) != 1 or not visible(poses[0], (11, 12, 23, 24), cfg.visibility):
            self.support_hold.reset()
            self.bar.stable.reset()
            if running and (lost or len(poses) > 1):
                self.identity_lost = True
            return Observation(occupied=occupied, fatal=self.identity_lost,
                               issue="Multiple people in test area" if len(poses) > 1 else "Athlete not fully visible")
        p = poses[0]
        scale = scale_of(p)
        if scale < cfg.min_shoulder_pixels:
            self.support_hold.reset()
            self.bar.stable.reset()
            if lost:
                self.identity_lost = True
            return Observation(present=True, occupied=occupied, fatal=self.identity_lost,
                               issue="Move camera closer - athlete too small")
        hip = ((p[23].x + p[24].x) / 2, (p[23].y + p[24].y) / 2)
        if self.anchor is not None:
            x, y, old_scale = self.anchor
            if hypot(hip[0] - x, hip[1] - y) > old_scale * 1.5 or not 0.65 < scale / old_scale < 1.5:
                if running or self.region is not None:
                    self.identity_lost = True
                else:
                    # Before selecting a station, discard standing/bar evidence from the previous body.
                    self.support = None
                    self.support_hold.reset()
                    self.bar.candidate = None
                    self.bar.stable.reset()
        if lost:
            self.identity_lost = True
        if self.identity_lost:
            return Observation(present=True, occupied=occupied, fatal=True, issue="Athlete identity uncertain")
        self.anchor = (*hip, scale)
        self.last_seen = now
        self.landmarks = p
        lines = image_lines(frame, scale)
        bar = self.bar.update(lines, p, scale, now)
        if bar is not None:
            if self.region is None:
                center = (p[11].x + p[12].x) / 2
                self.region = (max(center - scale * 1.75, bar.x1 - scale * 0.25),
                               min(center + scale * 1.75, bar.x2 + scale * 0.25))
            if self.camera_motion.moved(frame, p, scale):
                self.bar.failed = True
                return Observation(present=True, occupied=occupied, fatal=True, issue="Camera moved")
        # Pose eyes/nose approximate head top for the gesture only, never chin clearance.
        head = min((p[i].y for i in (0, 1, 2, 3, 4, 5, 6) if visible(p, (i,), cfg.visibility)), default=None)
        raised = head is not None and any(visible(p, (i,), cfg.visibility) and p[i].y < head - scale * 0.15 for i in (15, 16))
        # A raised hand must be associated with a real candidate above the athlete.
        raised = raised and (bar is not None or self.bar.candidate is not None)
        arms = visible(p, (11, 12, 13, 14, 15, 16), cfg.visibility)
        candidate = bar or self.bar.candidate
        wrist_points = (p[15], p[16])
        hands = palm_points(p, scale, cfg.visibility) or wrist_points
        grip = bool(candidate and arms and all(candidate.distance(hand) <= cfg.grip_distance * scale
                    and candidate.x1 - scale * 0.15 <= hand.x <= candidate.x2 + scale * 0.15 for hand in hands))
        feet_visible = visible(p, FEET, cfg.visibility)
        foot_y = max(p[i].y for i in FEET) if feet_visible else None
        if feet_visible and visible(p, (25, 26), cfg.visibility) and not grip and not running:
            standing = all(angle(p[h], p[k], p[a]) >= cfg.straight_angle for h, k, a in ((23, 25, 27), (24, 26, 28)))
            if self.support_hold.check(standing, now, 0.3):
                if self.support is None or foot_y >= self.support[0]:
                    self.support = (foot_y, hip[1], scale)
        else:
            self.support_hold.reset()
        lifted = feet_clear = False
        if feet_visible and self.support is not None:
            floor, old_hip, old_scale = self.support
            feet_clear = foot_y < floor - old_scale * cfg.clearance_margin
            lifted = (foot_y < floor - old_scale * cfg.lift_distance
                      and hip[1] < old_hip - old_scale * cfg.lift_distance)
        if bar is None:
            issue = "Bar moved or obscured" if self.bar.failed else "Locating bar - keep bar and both wrists visible"
            return Observation(present=True, raised=raised, occupied=occupied, fatal=self.bar.failed, issue=issue)
        wrists = visible(p, (15, 16), cfg.visibility)
        released = wrists and all(bar.distance(point) > scale * cfg.release_distance for point in (*hands, *wrist_points))
        if not arms:
            return Observation(present=True, raised=raised, released=released, occupied=occupied,
                               unobservable=True, issue="Arms obscured")
        straight = all(angle(p[s], p[e], p[w]) >= cfg.straight_angle for s, e, w in ((11, 13, 15), (12, 14, 16)))
        below = all(p[i].y > bar.y(p[i].x) for i in (11, 12, 23, 24))
        bottom = grip and straight and below
        if grip:
            self.chin = self._face(frame, p, timestamp_ms, scale)
        face_ok = self.chin is not None
        possible_swing = (grip and feet_visible
                          and abs((p[27].x + p[28].x) / 2 - hip[0]) > scale * cfg.swing_distance)
        valid = face_ok and grip and feet_clear and not possible_swing
        top = valid and self.chin[1] < bar.y(self.chin[0]) - scale * cfg.chin_margin
        issue = ""
        if not running and not lifted:
            issue = "Show full body before mounting; waiting for feet/body lift"
        elif grip and not feet_visible:
            issue = "Feet obscured - clearance unavailable"
        elif grip and not feet_clear:
            issue = "Feet too close to standing level - teacher review"
        elif possible_swing:
            issue = "Possible swinging - teacher review"
        elif grip and not face_ok:
            issue = "Face obscured - chin clearance unavailable"
        return Observation(present=True, valid=valid, raised=raised,
                           hanging=bottom and lifted, bottom=bottom, top=top,
                           released=released, issue=issue, occupied=occupied,
                           unobservable=grip and (not feet_visible or not face_ok))
