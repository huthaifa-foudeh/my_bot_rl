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
