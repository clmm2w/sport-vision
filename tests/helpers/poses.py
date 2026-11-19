from math import cos, sin, radians
from sport_vision.exercises.situp_counter import Landmark


def pose(*, up=False, other_side=False, **changes):
    points = [Landmark(0, 0, 0)] * 33
    coordinates = {
        "shoulder": (11, 110, 95) if up else (11, 50, 150),
        "hip": (23, 110, 150),
        "elbow": (13, 148, 109) if up else (13, 36, 110),
        "knee": (25, 150, 110),
        "ankle": (27, 190, 150),
        "wrist": (15, 120, 83) if up else (15, 39, 144),
        "ear": (7, 119, 80) if up else (7, 34, 145),
    }
    for name, (index, x, y) in coordinates.items():
        points[index + other_side] = Landmark(*changes.get(name, (x, y, 1)))
    return points


def both_sides(first, second):
    return [left if left.visibility else right for left, right in zip(first, second)]


def transform(frame, *, scale=1, mirror=False):
    return [
        Landmark(
            110 + (point.x - 110) * scale * (-1 if mirror else 1),
            150 + (point.y - 150) * scale,
            point.visibility,
        )
        for point in frame
    ]


def core(up=False, angle=None, shift=0):
    frame = pose(up=up)
    frame = [p if i in (7, 11, 15, 23, 25) else Landmark(0, 0, 0) for i, p in enumerate(frame)]
    if angle is not None:
        frame[11] = Landmark(110 - 60 * cos(radians(angle)), 150 - 60 * sin(radians(angle)), 1)
    return [Landmark(p.x + shift, p.y, p.visibility) for p in frame]
