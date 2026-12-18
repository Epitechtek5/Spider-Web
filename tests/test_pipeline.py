from demineur.decision import RandomDecision
from demineur.schema import BoardState, Move, Moves
from demineur.sim import MinesweeperSim, play
from demineur.vision import MockVision


class FirstHiddenDecision:
    """Décision déterministe minimale : révèle la première case cachée (hors 1er coup au centre)."""

    def decide(self, state: BoardState) -> Moves:
        if state.status != "playing":
            return Moves()
        for r in range(state.rows):
            for c in range(state.cols):
                if state.grid[r][c] == "?":
                    return Moves(moves=[Move(action="reveal", r=r, c=c, confidence="guess")])
        return Moves()


def test_game_loop_terminates_with_a_result():
    for seed in range(10):
        r = play(RandomDecision(seed=seed), "easy", seed=seed)
        assert r["result"] in ("won", "lost")
        assert r["invalid"] == 0


def test_play_is_reproducible():
    a = play(FirstHiddenDecision(), "easy", seed=7)
    b = play(FirstHiddenDecision(), "easy", seed=7)
    assert a == b


def test_stuck_when_decision_returns_nothing():
    class Nothing:
        def decide(self, state):
            return Moves()

    assert play(Nothing(), "easy", seed=0)["result"] == "stuck"


def test_sim_state_matches_schema_contract():
    state = MinesweeperSim.from_preset("easy", seed=0).state()
    assert state.geometry is not None and state.status == "playing"
    assert set("".join(state.grid)) == {"?"}


def test_mock_vision_sequence():
    a = BoardState(rows=1, cols=2, grid=["??"])
    b = BoardState(rows=1, cols=2, grid=["1?"])
    v = MockVision([a, b])
    assert v.analyze(b"") == a and v.analyze(b"") == b and v.analyze(b"") == b
