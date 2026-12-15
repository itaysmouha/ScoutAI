from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Boxes

from ml.eval.stages import (
    COCO_IDS,
    Pred,
    ball_track,
    camera_cuts,
    clip_images,
    grass_share,
    jersey_teams,
    main_camera,
    motion_breaks,
    person_heights,
    shirt_colour,
    top_ball,
    track,
    yolo_preds,
)


def boxes(*rows):
    # One row per box: x1, y1, x2, y2, confidence, class id
    return Boxes(torch.tensor(rows), orig_shape=(1080, 1920))


def test_coco_boxes_become_person_and_ball_preds():
    # COCO class 0 is person, 32 is sports ball
    assert yolo_preds(
        boxes(
            [100.0, 300.0, 150.0, 400.0, 0.5, 0.0],
            [900.0, 500.0, 912.0, 512.0, 0.25, 32.0],
        ),
        COCO_IDS,
    ) == [
        Pred("person", 0.5, 100, 300, 50, 100),
        Pred("ball", 0.25, 900, 500, 12, 12),
    ]


def test_fine_tuned_boxes_keep_their_football_roles():
    # The fine-tuned model's names, in gsr_to_yolo.CLASSES order
    names = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
    assert yolo_preds(
        boxes(
            [100.0, 300.0, 150.0, 400.0, 0.75, 2.0],
            [900.0, 500.0, 912.0, 512.0, 0.5, 3.0],
        ),
        names,
    ) == [
        Pred("referee", 0.75, 100, 300, 50, 100),
        Pred("ball", 0.5, 900, 500, 12, 12),
    ]


def test_top_ball_keeps_every_person_and_only_the_best_ball():
    people = [Pred("player", 0.9, 0, 0, 10, 20), Pred("referee", 0.8, 50, 0, 10, 20)]
    balls = [
        Pred("ball", s, 100 + 50 * i, 0, 12, 12) for i, s in enumerate([0.2, 0.7, 0.4])
    ]
    assert top_ball(people + balls) == people + [balls[1]]
    assert top_ball(people) == people


def player(frame: int, x: float = 100.0, score: float = 0.9, cls: str = "player") -> Pred:
    """A person box that moves 5 px right per frame."""
    return Pred(cls, score, x + 5 * frame, 300, 50, 100)


def by_x(preds: list[Pred]) -> list[Pred]:
    return sorted(preds, key=lambda p: p.x)


def test_track_gives_each_moving_player_one_id_and_keeps_its_detected_box():
    frames = {f: [player(f), player(f, x=900, score=0.8)] for f in (1, 2, 3)}

    tracked = track(frames)

    ids = [[p.track_id for p in by_x(tracked[f])] for f in frames]
    assert ids[0] == ids[1] == ids[2] and len(set(ids[0])) == 2
    for f in frames:  # the detection itself, not the Kalman filter's estimate
        assert [replace(p, track_id=None) for p in by_x(tracked[f])] == frames[f]


def test_track_follows_a_player_with_two_role_boxes_as_one_track():
    # Per-class NMS (#26) can keep a player and a referee box on one person;
    # ByteTrack ignores classes, so the second box would start a ghost track.
    frames = {
        f: [player(f), Pred("referee", 0.6, 101 + 5 * f, 301, 50, 100)]
        for f in (1, 2, 3)
    }

    tracked = track(frames)

    assert all([p.cls for p in ps] == ["player"] for ps in tracked.values())
    assert len({p.track_id for ps in tracked.values() for p in ps}) == 1


def test_a_track_lost_longer_than_the_buffer_comes_back_with_a_new_id():
    # Frames 3-39 have no boxes, so they have no entry (as in the worker's saved
    # detections), but the tracker must still count them as frames lost.
    still = Pred("player", 0.9, 100, 300, 50, 100)
    tracked = track({1: [still], 2: [still], 40: [still], 41: [still]})

    assert tracked[41][0].track_id != tracked[2][0].track_id


def test_track_settings_override_bytetrack_yaml():
    # The same 37-frame gap as above, but a 50-frame buffer waits it out (#31).
    still = Pred("player", 0.9, 100, 300, 50, 100)
    tracked = track({1: [still], 2: [still], 40: [still], 41: [still]}, track_buffer=50)

    assert tracked[41][0].track_id == tracked[2][0].track_id


def test_a_stricter_same_object_iou_keeps_both_role_boxes():
    # The two boxes overlap at IoU 0.94, under 0.99, so both start tracks.
    frames = {
        f: [player(f), Pred("referee", 0.6, 101 + 5 * f, 301, 50, 100)]
        for f in (1, 2, 3)
    }

    tracked = track(frames, same_object_iou=0.99)

    assert len({p.track_id for ps in tracked.values() for p in ps}) == 2


def test_track_rejects_an_unknown_setting():
    # A typo in a tuning --param would otherwise tune nothing, silently.
    with pytest.raises(TypeError, match="track_bufer"):
        track({1: [player(1)]}, track_bufer=50)


def test_botsort_keeps_a_players_id_while_the_camera_pans():
    # The camera pans 60 px a frame past a standing player whose box is 50 px
    # wide, so his boxes in consecutive frames don't overlap. BoT-SORT's camera-
    # motion compensation (#32) measures the pan from the background texture
    # and shifts every track's predicted box by it.
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(rng.integers(0, 256, (360, 900), dtype=np.uint8), (0, 0), 3)
    view = {f: cv2.cvtColor(scene[:, 60 * (f - 1) : 60 * (f - 1) + 640], cv2.COLOR_GRAY2BGR) for f in (1, 2, 3, 4)}
    frames = {f: [Pred("player", 0.9, 400 - 60 * (f - 1), 150, 50, 100)] for f in view}

    bytetrack = track(frames)
    botsort = track(frames, images=view.get, tracker="botsort")

    first = botsort[1][0].track_id
    assert [p.track_id for f in (2, 3, 4) for p in botsort[f]] == [first] * 3
    assert first not in [p.track_id for f in (2, 3, 4) for p in bytetrack[f]]


def test_clip_images_reads_a_frame_by_its_number(tmp_path):
    (tmp_path / "img1").mkdir()
    cv2.imwrite(str(tmp_path / "img1" / "000003.jpg"), np.zeros((4, 6, 3), np.uint8))

    assert clip_images(tmp_path)(3).shape == (4, 6, 3)


def test_clip_images_fails_on_a_missing_frame(tmp_path):
    # cv2.imread returns None for a missing jpg, and BoT-SORT would then skip
    # camera-motion compensation for that frame without a word.
    (tmp_path / "img1").mkdir()

    with pytest.raises(FileNotFoundError, match="000003.jpg"):
        clip_images(tmp_path)(3)


def test_a_low_score_box_extends_its_track():
    # ByteTrack's second pass: a 0.15 box can't start a track but continues one,
    # e.g. a player half hidden behind another.
    frames = {
        1: [player(1), player(1, x=900)],
        2: [player(2, x=900, score=0.15), player(2)],  # low box first
    }

    tracked = track(frames)

    assert by_x(tracked[2]) == [
        replace(p, track_id=q.track_id)
        for p, q in zip(by_x(frames[2]), by_x(tracked[1]))
    ]


def pan(hue: int, seed: int, n: int) -> list[np.ndarray]:
    """n BGR frames of a camera panning 20 px a frame across a textured scene
    of mostly one hue, like the pitch in a broadcast."""
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(
        rng.integers(0, 256, (180, 320 + 20 * n), dtype=np.uint8), (0, 0), 3
    )
    hsv = np.dstack([hue + noise // 32, np.full_like(noise, 200), noise])
    scene = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return [scene[:, 20 * i : 20 * i + 320] for i in range(n)]


def test_camera_cuts_finds_the_first_frame_of_a_new_shot():
    frames = pan(hue=40, seed=0, n=10) + pan(hue=110, seed=1, n=10)

    assert camera_cuts(motion_breaks(frames)) == [11]


def test_a_cut_between_two_shots_of_the_same_colours_is_found():
    # Two shots of one stadium share their colours, so only where things are
    # tells them apart.
    frames = pan(hue=40, seed=0, n=10) + pan(hue=40, seed=1, n=10)

    assert camera_cuts(motion_breaks(frames)) == [11]


def test_camera_cuts_ignores_a_pan():
    assert camera_cuts(motion_breaks(pan(hue=40, seed=0, n=20))) == []


@pytest.mark.xfail(
    strict=True,
    reason="known false cut (#33): the band dominates optical flow's coarsest "
    "pyramid level; see motion_breaks()",
)
def test_a_band_of_the_picture_changing_colour_is_not_a_cut():
    # Like an LED advertising board switching on while the camera pans: the
    # rest of the picture still moves with the camera.
    frames = [f.copy() for f in pan(hue=40, seed=0, n=10)]
    for img in frames[5:]:
        img[:30] = 255  # the top sixth turns white from frame 6

    assert camera_cuts(motion_breaks(frames)) == []


def test_still_shots_have_no_cut_until_the_picture_changes():
    a, b = pan(hue=40, seed=0, n=1)[0], pan(hue=110, seed=1, n=1)[0]

    assert camera_cuts(motion_breaks([a] * 5 + [b] * 5)) == [6]


def test_ids_stay_unique_over_several_cuts_with_several_players():
    # Three shots of two players; the second cut lands on a frame with no
    # boxes. Each shot's IDs must start past every ID used before, not just
    # the last shot's.
    frames = {f: [player(f), player(f, x=900)] for f in (1, 2, 3, 4, 6, 7)}

    tracked = track(frames, cuts=[3, 5])

    shots = [{p.track_id for f in fs for p in tracked.get(f, [])} for fs in ((1, 2), (3, 4), (6, 7))]
    assert [len(s) for s in shots] == [2, 2, 2]
    assert len(set().union(*shots)) == 6


def test_a_cut_starts_new_tracks_that_share_no_id_with_the_last_shot():
    # The same spot after a cut shows someone else, in another shot. Ultralytics'
    # reset() restarts IDs at 1, so without care the first new track would
    # reuse the last shot's first ID.
    frames = {f: [player(f)] for f in (1, 2, 3, 4)}

    tracked = track(frames, cuts=[3])

    before = {p.track_id for f in (1, 2) for p in tracked[f]}
    after = {p.track_id for f in (3, 4) for p in tracked[f]}
    assert len(before) == len(after) == 1 and not before & after
    assert all(len(tracked[f]) == 1 for f in frames)  # a new shot's first box is kept


def test_a_picture_without_corners_shows_no_cut():
    # A plain grey or black picture gives optical flow nothing to follow, so it
    # can't show a cut. A cut into it is still found from the picture before.
    grey = np.full((180, 320, 3), 128, np.uint8)
    shot = pan(hue=40, seed=0, n=1)[0]

    assert camera_cuts(motion_breaks([grey] * 3 + [shot] * 2 + [grey])) == [6]


def ball(x, score, y=500):
    return Pred("ball", score, x, y, 14, 14)


PLAYER = Pred("player", 0.9, 0, 0, 50, 100)
LOOSE = {"gate": 30, "low": 0.1, "restart": 0.5, "max_gap": 5, "switch": 0.95}


def balls(tracked):
    """Frame -> x of its ball, for the frames that have one."""
    xs = {f: [p.x for p in ps if p.cls == "ball"] for f, ps in tracked.items()}
    assert all(len(x) <= 1 for x in xs.values()), "more than one ball in a frame"
    return {f: x[0] for f, x in xs.items() if x}


def test_ball_track_follows_the_ball_past_a_higher_scoring_false_one():
    frames = {1: [ball(100, 0.9)], 2: [ball(110, 0.5), ball(900, 0.8)]}
    assert balls(ball_track(frames, **LOOSE)) == {1: 100, 2: 110}


def test_ball_track_drops_a_ball_that_jumps_too_far():
    frames = {1: [ball(100, 0.9)], 2: [ball(900, 0.9)]}
    assert balls(ball_track(frames, **LOOSE)) == {1: 100}


def test_ball_track_needs_restart_score_to_start():
    frames = {1: [ball(100, 0.4)], 2: [ball(110, 0.6)], 3: [ball(120, 0.2)]}
    assert balls(ball_track(frames, **LOOSE)) == {2: 110, 3: 120}


def test_ball_track_fills_a_short_gap_with_the_lower_end_score():
    frames = {1: [ball(100, 0.9)], 4: [ball(160, 0.6, y=530)]}
    tracked = ball_track(frames, **LOOSE)
    assert balls(tracked) == {1: 100, 2: 120, 3: 140, 4: 160}
    filled = [p for p in tracked[2] if p.cls == "ball"][0]
    assert (filled.y, filled.score) == (510, 0.6)


def test_ball_track_gate_grows_with_the_frames_since_the_last_ball():
    # 150 px in 5 frames is 30 px a frame: in the gate, although 0.3 < restart
    frames = {1: [ball(100, 0.9)], 6: [ball(250, 0.3)]}
    assert balls(ball_track(frames, **LOOSE))[6] == 250


def test_ball_track_leaves_a_long_gap_and_restarts_anywhere():
    frames = {1: [ball(100, 0.9)], 8: [ball(900, 0.9)]}  # 6 missing frames > 5
    assert balls(ball_track(frames, **LOOSE)) == {1: 100, 8: 900}


def test_ball_track_restarts_at_a_cut_without_filling_across_it():
    frames = {1: [ball(100, 0.9)], 3: [ball(120, 0.4)], 4: [ball(800, 0.9)]}
    # cut at 3: the 0.4 ball can't start a track, and no fill from frame 1
    assert balls(ball_track(frames, cuts=[3], **LOOSE)) == {1: 100, 4: 800}


def test_ball_track_keeps_every_other_box():
    frames = {1: [PLAYER, ball(100, 0.9), ball(500, 0.2)], 2: [PLAYER]}
    tracked = ball_track(frames, **LOOSE)
    assert tracked[1] == [PLAYER, ball(100, 0.9)]
    assert tracked[2] == [PLAYER]


def test_ball_track_jumps_to_a_strong_ball_outside_the_gate():
    # locked on a false ball at 100-110, the real one scores past switch
    frames = {1: [ball(100, 0.9)], 2: [ball(110, 0.5), ball(900, 0.97)]}
    assert balls(ball_track(frames, **LOOSE)) == {1: 100, 2: 900}


def test_ball_track_does_not_fill_the_gap_before_a_jump():
    frames = {1: [ball(100, 0.9)], 3: [ball(900, 0.97)]}
    assert balls(ball_track(frames, **LOOSE)) == {1: 100, 3: 900}


def test_a_strong_ball_in_the_gate_beats_a_stronger_one_outside_it():
    frames = {1: [ball(100, 0.9)], 2: [ball(110, 0.96), ball(900, 0.97)]}
    assert balls(ball_track(frames, **LOOSE)) == {1: 100, 2: 110}


def test_grass_share_is_the_share_of_pitch_green_pixels():
    green = np.zeros((180, 320, 3), np.uint8)
    green[:] = cv2.cvtColor(np.uint8([[[50, 200, 150]]]), cv2.COLOR_HSV2BGR)
    stands = green.copy()
    stands[:90] = 128  # grey top half, like the crowd above the pitch

    shares = list(grass_share([green, stands, np.full_like(green, 128)]))

    assert shares == pytest.approx([1.0, 0.5, 0.0], abs=0.01)


def test_person_heights_is_each_frames_median_box_height_over_the_frame_height():
    boxes = [(1, 100.0), (1, 300.0), (1, 200.0), (3, 540.0)]

    assert person_heights(boxes, frames=3, frame_height=1000) == [0.2, 0.0, 0.54]


def test_main_camera_needs_grass_and_small_people():
    # A cut at every frame, so each frame is a shot of its own.
    grass = [0.6, 0.1, 0.6, 0.6]
    people = [0.1, 0.1, 0.5, 0.0]  # frame 3: a close-up; frame 4: nobody found

    assert main_camera(grass, people, cuts=[2, 3, 4]) == [True, False, False, True]


def test_main_camera_decides_by_majority_in_each_shot():
    # Shot 1 (frames 1-3) has one odd frame and is kept whole; shot 2 (4-6)
    # is mostly crowd and dropped whole; shot 3 (7-8) is a tie and kept.
    grass = [0.6, 0.1, 0.6, 0.1, 0.1, 0.6, 0.6, 0.1]

    assert main_camera(grass, [0.1] * 8, cuts=[4, 7]) == [True] * 3 + [False] * 3 + [True] * 2


GRASS = (40, 150, 40)  # BGR
RED, BLUE, YELLOW = (30, 30, 200), (200, 60, 30), (40, 220, 230)


def lab(bgr):
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


def pitch(*people):
    """A grass image with a person per (box, shirt BGR): a shirt over the top
    half of the box, on a body a fifth of the box wide, so most of the torso
    crop is grass and a median without the grass mask would be green."""
    img = np.full((400, 600, 3), GRASS, np.uint8)
    for p, shirt in people:
        x, y, w, h = int(p.x), int(p.y), int(p.w), int(p.h)
        img[y : y + h // 2, x + 2 * w // 5 : x + 3 * w // 5] = shirt
        img[y + h // 2 : y + h, x + 2 * w // 5 : x + 3 * w // 5] = (20, 20, 20)  # shorts
    return img


def test_shirt_colour_is_the_shirt_not_the_grass_around_it():
    p = Pred("player", 0.9, 100, 100, 60, 120)

    assert np.allclose(shirt_colour(pitch((p, RED)), p), lab(RED)[1:], atol=2)


def two_teams(top, bottom, n=4, cls="player"):
    """n boxes in a row at y=50 and n at y=250, as (Pred, shirt BGR) pairs."""
    return [(Pred(cls, 0.9, 20 + 70 * i, y, 40, 100), shirt) for y, shirt in ((50, top), (250, bottom)) for i in range(n)]


def test_jersey_teams_splits_players_by_shirt_colour():
    people = two_teams(RED, BLUE)

    teams = [p.team for p in jersey_teams({1: [p for p, _ in people]}, lambda f: pitch(*people))[1]]

    assert None not in teams
    assert len(set(teams[:4])) == 1 and len(set(teams[4:])) == 1
    assert teams[0] != teams[4]


def test_jersey_teams_splits_by_kit_not_by_sun_and_shade():
    # White and yellow kits, half of each team in shade: by lightness the sunny
    # white and yellow shirts are closer to each other than to their own
    # team-mates in shade (SNGS-041 and SNGS-050 on the tune split).
    people = [
        (Pred("player", 0.9, 20 + 70 * i, y, 40, 100), shirt)
        for i, (y, shirt) in enumerate(
            [(50, (235, 235, 235)), (50, (40, 225, 235)), (250, (60, 60, 60)), (250, (0, 100, 110))] * 2
        )
    ]

    teams = [p.team for p in jersey_teams({1: [p for p, _ in people]}, lambda f: pitch(*people))[1]]

    white, yellow = teams[0::2], teams[1::2]
    assert len(set(white)) == 1 and len(set(yellow)) == 1 and white[0] != yellow[0]


def test_a_goalkeeper_joins_the_team_with_the_nearest_shirt_colour():
    # A yellow keeper is closer to red than to blue.
    people = [*two_teams(RED, BLUE, n=2), (Pred("goalkeeper", 0.9, 400, 150, 40, 100), YELLOW)]

    out = jersey_teams({1: [p for p, _ in people]}, lambda f: pitch(*people))[1]

    assert out[0].team == out[1].team != out[2].team == out[3].team
    assert out[4].team == out[0].team


def test_boxes_called_referee_are_split_into_teams_like_players():
    # The detector calls a whole team referees in some games (#26).
    people = [*two_teams(RED, BLUE, n=2)[:2], *two_teams(RED, BLUE, n=2, cls="referee")[2:]]
    frames = {1: [p for p, _ in people], 2: [Pred("ball", 0.5, 300, 300, 10, 10)]}

    out = jersey_teams(frames, lambda f: pitch(*people))

    assert None not in [p.team for p in out[1]]
    assert out[1][0].team == out[1][1].team != out[1][2].team == out[1][3].team
    assert out[2] == frames[2]
