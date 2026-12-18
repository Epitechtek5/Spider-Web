from demineur.schema import Move, Moves
from demineur.sim import MinesweeperSim


def test_first_click_is_safe_and_opens_area():
    for seed in range(50):
        sim = MinesweeperSim(8, 10, 10, seed=seed)
        assert sim.reveal(4, 5)
        assert sim.status in ("playing", "won")
        assert sim.state().grid[4][5] == "."  # zéro mine autour du 1er clic


def test_invalid_moves():
    sim = MinesweeperSim(8, 10, 10, seed=1)
    sim.reveal(4, 5)
    assert not sim.reveal(4, 5)      # déjà révélé
    assert not sim.reveal(99, 0)     # hors plateau
    assert not sim.toggle_flag(4, 5)  # drapeau sur case révélée


def test_flag_blocks_reveal_and_updates_counter():
    sim = MinesweeperSim(8, 10, 10, seed=1)
    sim.reveal(4, 5)
    hidden = next((r, c) for r in range(8) for c in range(10) if sim.state().grid[r][c] == "?")
    assert sim.toggle_flag(*hidden)
    assert sim.state().mines_left == 9
    assert not sim.reveal(*hidden)
    assert sim.toggle_flag(*hidden) and sim.state().mines_left == 10


def test_loss_shows_mines():
    sim = MinesweeperSim(8, 10, 10, seed=3)
    sim.reveal(4, 5)
    mine = next(iter(sim.mines))
    sim.apply(Moves(moves=[Move(action="reveal", r=mine[0], c=mine[1])]))
    st = sim.state()
    assert st.status == "lost" and "*" in "".join(st.grid)
