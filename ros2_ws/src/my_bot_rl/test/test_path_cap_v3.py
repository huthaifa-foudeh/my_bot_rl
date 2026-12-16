"""Phase 5 part 1 caps the start-goal graph path (perlin.MAX_PATH_M), set from the published state."""
import random

from my_bot_rl.agent import v3_common as v3
from my_bot_rl.terrain import perlin


def _line_graph(n=26):
    nodes = [(float(i), 0.0) for i in range(n)]
    adj = [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]
    return nodes, adj


def _paths(n_draws=300):
    nodes, adj = _line_graph()
    rng = random.Random(0)
    out = []
    for _ in range(n_draws):
        s, g, _ = perlin._pick_maze_start_goal_yaw(nodes, adj, 5, rng)
        out.append(perlin._graph_shortest_path_len(adj, nodes, s, g))
    return out


def test_phase5_path_cap_follows_the_state():
    try:
        v3.apply_path_cap({"p5_max_path": v3.p5_path_cap(5, 1)})
        assert perlin.MAX_PATH_M == {5: 12.0}
        assert max(_paths()) <= 12.0 + 1e-6
        v3.apply_path_cap({"p5_max_path": v3.p5_path_cap(5, 2)})
        assert perlin.MAX_PATH_M == {} and max(_paths()) > 12.0
        assert v3.p5_path_cap(6, 1) is None
    finally:
        perlin.MAX_PATH_M.clear()


def _fixed_dist_share(phase, n_draws=400):
    nodes, adj = _line_graph()
    rng = random.Random(1)
    d = []
    for _ in range(n_draws):
        s, g, _ = perlin._pick_maze_start_goal_yaw(nodes, adj, phase, rng)
        d.append(abs(nodes[s][0] - nodes[g][0]))
    return sum(7.0 <= x <= 8.8 for x in d) / len(d)


def test_phase6a_uses_phase5_start_rules():
    try:
        assert v3.p6_start_rules(6, 1) == 5 and v3.p6_start_rules(6, 2) is None and v3.p6_start_rules(5, 1) is None
        v3.apply_path_cap({"p6_start_rules": v3.p6_start_rules(6, 1)})
        assert perlin.START_RULES_FROM == {6: 5}
        assert _fixed_dist_share(6) > 0.35                 # half the starts at the fixed 7-8.8 m distance
        v3.apply_path_cap({"p6_start_rules": v3.p6_start_rules(6, 2)})
        assert perlin.START_RULES_FROM == {}
        assert _fixed_dist_share(6) < 0.25                 # phase-6 starts: all random distances
    finally:
        perlin.START_RULES_FROM.clear()
