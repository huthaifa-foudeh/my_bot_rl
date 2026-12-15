from my_bot_rl.env.nav_env_v3 import NOVELTY_PATIENCE, NOVELTY_PATIENCE_MAX, NoveltyCut, novelty_patience


def test_patience_scales_with_path_length():
    assert novelty_patience(None) == NOVELTY_PATIENCE
    assert novelty_patience(float("nan")) == NOVELTY_PATIENCE
    assert novelty_patience(5.0) == NOVELTY_PATIENCE
    assert novelty_patience(11.0) == NOVELTY_PATIENCE
    assert novelty_patience(14.0) == 108
    assert novelty_patience(18.0) == 132
    assert novelty_patience(20.0) == 144
    assert novelty_patience(26.0) == 180
    assert novelty_patience(60.0) == NOVELTY_PATIENCE_MAX
    vals = [novelty_patience(m) for m in range(0, 30)]
    assert vals == sorted(vals)


def test_cut_respects_patience():
    nc = NoveltyCut()
    nc.reset(0.5, 0.5, 10.0)
    nc.patience = 120
    cuts = [nc.update(0.5, 0.5, 10.0) for _ in range(130)]
    assert cuts.index(True) == 119
