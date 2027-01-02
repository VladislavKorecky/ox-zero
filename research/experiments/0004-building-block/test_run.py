"""Tests of the decisions in the plan, on made-up scores instead of trainings."""

import json

import pytest
from blocks import ORIGIN, Block

LEAKY, SWISH, MISH = (Block(a, False, False) for a in ("leaky", "swish", "mish"))
ORDER, POOLING = Block("relu", True, False), Block("relu", False, True)
NOISE = {10: 0.001, 11: -0.001, 12: 0.0005, 13: -0.0005}


def test_better_needs_more_than_3_2_standard_errors(runner):
    # Differences 1, 2, 3, 4: mean 2.5, standard error 0.645, so 3.87 standard errors.
    assert runner.better([0, 0, 0, 0], [1, 2, 3, 4])
    # Differences 0, 2, 3, 4: mean 2.25, standard error 0.854, so 2.63 standard errors.
    assert not runner.better([0, 0, 0, 0], [0, 2, 3, 4])
    assert not runner.better([1, 2, 3, 4], [0, 0, 0, 0])


def test_a_training_that_diverged_is_never_better(runner):
    inf = float("inf")
    assert not runner.better([inf, 1, 1, 1], [2, 2.1, 2, 2])
    assert runner.better([1, 1, 1, 1], [inf, 2, 2, 2])
    assert not runner.better([inf] * 4, [inf] * 4)


def test_winner_is_the_simplest_that_the_lowest_is_not_better_than(runner):
    both = Block("mish", False, True)
    scores = {
        ORIGIN: [3.0, 3.1, 3.0, 3.1],
        MISH: [2.0, 2.1, 2.0, 2.1],
        both: [1.99, 2.11, 1.98, 2.1],  # lowest, but not clearly below Mish alone
    }
    assert runner.pick(scores, {ORIGIN: 9, MISH: 1, both: 9}) == MISH


def test_equally_simple_blocks_are_settled_by_speed(runner):
    scores = {MISH: [2.0, 2.1, 2.0, 2.1], SWISH: [2.01, 2.09, 2.0, 2.1]}
    assert runner.pick(scores, {MISH: 1, SWISH: 2}) == SWISH


class FakeExperiment:
    """Builds an Experiment whose trainings and timings are made up: each block's score is
    `level(block, size)` plus a little noise, and is lowest at the given learning rate."""

    def __init__(self, runner, out, level, best_rate=0.001, speeds=None):
        self.trained = []
        outer = self

        class Fake(runner.Experiment):
            def run_trainings(self, trainings):
                for t in trainings:
                    outer.trained.append(t)
                    score = level(t.block, t.size) + NOISE.get(t.seed, 0) * (1 + t.block.changes)
                    score += abs(t.rate - best_rate) * 10
                    yield t, {"policy": score - 1, "value": 1.0}

            def time_blocks(self, blocks, size):
                return {b: {"train": 1.0, "cpu": (speeds or {}).get(b, 100.0)} for b in blocks}

        self.experiment = Fake(None, out, runner.Durations())


def decisions(out):
    lines = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    return {k: v for line in lines if "decision" in line for k, v in line["decision"].items()}


def test_learning_rate_search_goes_one_step_beyond_an_edge(runner, tmp_path):
    fake = FakeExperiment(runner, tmp_path, lambda b, s: 3.0, best_rate=0.01)
    assert fake.experiment.rates([ORIGIN]) == {ORIGIN: 0.01}
    assert sorted({t.rate for t in fake.trained}) == [0.0003, 0.001, 0.003, 0.01]
    inside = FakeExperiment(runner, tmp_path / "b", lambda b, s: 3.0, best_rate=0.001)
    assert inside.experiment.rates([ORIGIN]) == {ORIGIN: 0.001}
    assert len(inside.trained) == 6


def run_all(fake):
    fake.experiment.part_1()
    fake.experiment.part_2()
    fake.experiment.part_3()


def additive(block, size):
    """Mish and pooling help, the order doesn't, and the gains add up."""
    return 3 - 0.3 * (block.activation == "mish") - 0.2 * block.pooling


def test_gains_that_add_up_need_no_second_look(runner, tmp_path):
    fake = FakeExperiment(runner, tmp_path, additive)
    run_all(fake)
    found = decisions(tmp_path)
    winner = Block("mish", False, True).name
    assert found["hypothesis 1"] == "confirmed" and found["hypothesis 2"] == "confirmed"
    assert found["hypothesis 3"] == "undecided" and found["hypothesis 4"] == "confirmed"
    assert found["winner at 4x16"] == winner and found["chosen block"] == winner
    assert {t.block for t in fake.trained if t.size == (8, 16)} == {
        ORIGIN,
        ORDER,
        Block("mish", False, True),
    }


def test_gains_that_do_not_add_up_bring_the_other_activations_back(runner, tmp_path):
    def level(block, size):
        # Mish is the best alone, but with pooling it is worse than pooling alone, and Swish wins.
        if block.pooling:
            return {"mish": 2.9, "swish": 2.2, "leaky": 2.95, "relu": 2.6}[block.activation]
        return {"mish": 2.5, "swish": 2.8, "leaky": 2.9, "relu": 3.0}[block.activation]

    fake = FakeExperiment(runner, tmp_path, level)
    run_all(fake)
    found = decisions(tmp_path)
    assert found["hypothesis 4"] == "wrong"
    # The best of the eight is Mish alone, so the others are compared without pooling.
    assert found["winner at 4x16"] == MISH.name
    confirming = {t.seed for t in fake.trained if t.scored_on == "compare"} - {10, 11, 12, 13}
    assert confirming == {20, 21, 22, 23}


def test_an_order_that_helps_deeper_networks_is_tried_on_the_winner(runner, tmp_path):
    def level(block, size):
        deep = size == (8, 16)
        return 3 - 0.3 * (block.activation == "mish") + (-0.4 if deep else 0.1) * block.before

    fake = FakeExperiment(runner, tmp_path, level)
    run_all(fake)
    found = decisions(tmp_path)
    assert found["hypothesis 3"] == "confirmed"
    assert found["winner at 4x16"] == MISH.name
    assert found["chosen block"] == Block("mish", True, False).name


def test_origins_block_stays_when_nothing_is_better(runner, tmp_path):
    fake = FakeExperiment(runner, tmp_path, lambda b, s: 3.0)
    run_all(fake)
    found = decisions(tmp_path)
    assert found["hypothesis 1"] == "wrong" and found["hypothesis 2"] == "wrong"
    assert found["chosen block"] == ORIGIN.name


@pytest.mark.parametrize(("speed", "waits"), [(79.0, True), (81.0, False)])
def test_a_block_over_20_percent_slower_waits_for_matches(runner, tmp_path, speed, waits):
    winner = Block("mish", False, True)
    run_all(FakeExperiment(runner, tmp_path, additive, speeds={winner: speed}))
    assert decisions(tmp_path)["waits for matches"] is waits


def test_finished_trainings_are_not_repeated(runner, tmp_path):
    first = FakeExperiment(runner, tmp_path, additive)
    first.experiment.part_1()
    again = FakeExperiment(runner, tmp_path, additive)
    again.experiment.part_1()
    assert first.trained and not again.trained


def test_a_part_needs_the_one_before(runner, tmp_path):
    with pytest.raises(SystemExit):
        FakeExperiment(runner, tmp_path, additive).experiment.part_2()


def test_a_failed_learning_check_stops_the_experiment(runner, tmp_path):
    fake = FakeExperiment(runner, tmp_path, additive)
    original = fake.experiment.run_trainings

    def worse_on_the_gpu(trainings):
        for t, losses in original(trainings):
            yield t, {k: v * (1.05 if t.device == "mps" else 1) for k, v in losses.items()}

    fake.experiment.run_trainings = worse_on_the_gpu
    with pytest.raises(SystemExit):
        fake.experiment.part_1()


def test_another_activation_can_win_in_the_second_look(runner, tmp_path):
    def level(block, size):
        # Mish is the best alone, the order hurts alone, and together they are the best of the
        # eight. With the order, though, Swish is better still.
        if block.before:
            return {"mish": 2.3, "swish": 2.0, "leaky": 3.2, "relu": 3.1}[block.activation]
        return {"mish": 2.5, "swish": 2.8, "leaky": 2.9, "relu": 3.0}[block.activation]

    fake = FakeExperiment(runner, tmp_path, level)
    run_all(fake)
    found = decisions(tmp_path)
    assert found["expected best"] == MISH.name and found["hypothesis 4"] == "wrong"
    assert found["winner at 4x16"] == Block("swish", True, False).name


def test_stored_boards_become_positions_with_the_right_side_to_move(runner):
    import numpy as np
    from oxox import Mark, parse_move, play, to_move

    from ox_zero.ai.alphazero.encoding import relative_board

    board = np.zeros(144, np.int8)
    empty = runner.position(board)
    assert to_move(empty) is Mark.X
    after = play(empty, parse_move("5,5", 12))
    assert runner.position(np.array(relative_board(after), np.int8)) == after


@pytest.mark.parametrize(
    ("growth", "expected"),
    [
        ([0.3, 0.31, 0.3, 0.29], "confirmed"),
        ([-0.3, -0.31, -0.3, -0.29], "wrong"),
        ([0.3, -0.31, 0.3, -0.29], "undecided"),
        ([float("-inf"), 0.3, 0.3, 0.3], "undecided"),  # a training diverged
        ([float("nan"), 0.3, 0.3, 0.3], "undecided"),
    ],
)
def test_hypothesis_3_needs_a_clear_and_finite_difference(runner, growth, expected):
    assert runner.sign_of(growth) == expected


def test_a_log_is_only_continued_with_the_same_setup(runner, tmp_path):
    path = tmp_path / "log.jsonl"
    setup = {"smoke": False, "code": "a", "torch": "1"}
    runner.check_setup(path, setup, accept_changes=False)  # nothing to continue yet
    path.write_text(json.dumps({"part": 1, "setup": setup}) + "\n")
    runner.check_setup(path, setup, accept_changes=False)
    for change in ({"code": "b"}, {"torch": "2"}, {"smoke": True}):
        with pytest.raises(SystemExit):
            runner.check_setup(path, setup | change, accept_changes=False)
    runner.check_setup(path, setup | {"code": "b"}, accept_changes=True)
    with pytest.raises(SystemExit):  # a smoke run never mixes with a real one
        runner.check_setup(path, setup | {"smoke": True}, accept_changes=True)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_a_learning_check_that_diverged_stops_the_experiment(runner, tmp_path, device):
    fake = FakeExperiment(runner, tmp_path, additive)
    original = fake.experiment.run_trainings

    def diverges(trainings):
        for t, losses in original(trainings):
            broken = t.device == device and t.seed == 0
            yield t, losses | ({"policy": float("inf")} if broken else {})

    fake.experiment.run_trainings = diverges
    with pytest.raises(SystemExit):
        fake.experiment.part_1()
