import numpy as np
from src.pipeline.tracking import Detection, link_tracks


def D(i, box):
    return Detection(i, float(i), box, 0.9, np.zeros((4, 4, 3), np.uint8))


def test_two_static_faces_stay_separate_when_size_order_flips():
    left, right = (100, 100, 200, 200), (400, 100, 500, 200)
    big_left, big_right = (90, 90, 210, 210), (390, 90, 510, 210)
    frames = [[D(i, big_left if i % 2 == 0 else left), D(i, right if i % 2 == 0 else big_right)]
              for i in range(6)]
    tracks = link_tracks(frames)
    assert len(tracks) == 2 and all(len(t) == 6 for t in tracks)


def test_gap_tolerance():
    b = (100, 100, 200, 200)
    frames = [[D(0, b)], [], [], [D(3, b)], [], [], [], [], [D(8, b)]]
    assert [len(t) for t in link_tracks(frames, max_gap=3)] == [2, 1]

def test_solo_fast_motion_links():
    a, b = (199, 167, 306, 274), (274, 133, 380, 239)    # real jump from single_face.mp4
    assert [len(t) for t in link_tracks([[D(0, a)], [D(1, b)]])] == [2]