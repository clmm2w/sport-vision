from sport_vision.exercises.situp_counter import Landmark


def pose(*, up=False, shift=0, obscured=False):
    points = [Landmark(0, 0, 0)] * 33
    points[23] = Landmark(150 + shift, 140, 1)
    points[25] = Landmark(190 + shift, 100, 1)
    points[11] = Landmark((165 if up else 100) + shift, 80 if up else 140, 1)
    points[13] = Landmark((188 if up else 105) + shift, 100, 0 if obscured else 1)
    points[27] = Landmark(222 + shift, 140, 1)
    points[7] = Landmark((178 if up else 87) + shift, 73 if up else 139, 1)
    points[15] = Landmark((174 if up else 86) + shift, 74 if up else 132, 1)
    return points
