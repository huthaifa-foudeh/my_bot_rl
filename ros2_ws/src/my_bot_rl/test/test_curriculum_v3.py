"""v3 curriculum helpers shared by the learner and the workers: how often the A* teacher drives, and who drives."""

from my_bot_rl.agent import v3_common as v3


def test_teacher_share_per_stage_and_switch():
    assert v3.teacher_freq(1, 0.0, True) == 0.0                     # stage 1: only the warm-up teacher
    assert v3.teacher_freq(3, 0.0, False) == 0.0                    # stage 3 as the spec: no teacher
    assert abs(v3.teacher_freq(3, 0.0, True) - 0.20) < 1e-9         # stage 3 when on: the stage-4 formula
    assert abs(v3.teacher_freq(3, 0.41, True) - v3.stage4_teacher_freq(0.41)) < 1e-9
    assert v3.teacher_freq(3, 0.75, True) == 0.0                    # fades out at SR100 >= 70 %
    for on in (False, True):                                        # stage 4 is the spec's, whatever the switch
        assert abs(v3.teacher_freq(4, 0.35, on) - 0.10) < 1e-9


def test_worker_mode():
    st = {"phase": 4, "stage4": False, "teacher_mode": "stage3", "teacher_freq": 0.08}
    assert v3.worker_mode(st, 4, have_actor=False, u=0.99) == "teacher_astar"      # no actor file yet
    assert v3.worker_mode({"teacher_mode": "warmup"}, 1, have_actor=True, u=0.99) == "teacher_v1"
    assert v3.worker_mode(st, 4, have_actor=True, u=0.05) == "teacher_astar"
    assert v3.worker_mode(st, 4, have_actor=True, u=0.08) == "student"
    off = {"phase": 4, "stage4": False, "teacher_mode": "off", "teacher_freq": 0.0}
    assert v3.worker_mode(off, 4, have_actor=True, u=0.0) == "student"
    assert v3.worker_mode({"phase": 4}, 4, have_actor=True, u=0.0) == "student"   # older state file: no share key
