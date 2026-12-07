import pytest

from train import lr_multiplier, shrink_total_steps, steps_for_budget, tokens_for_budget


def test_wsd_schedule():
    W, total = 100, 1000
    ds = int(total * 0.8)
    assert lr_multiplier(0, W, total, ds) == pytest.approx(1 / 100)
    assert lr_multiplier(49, W, total, ds) == pytest.approx(0.5)
    assert lr_multiplier(99, W, total, ds) == pytest.approx(1.0)
    assert lr_multiplier(100, W, total, ds) == 1.0
    assert lr_multiplier(799, W, total, ds) == 1.0
    assert lr_multiplier(800, W, total, ds) == pytest.approx(1.0)
    assert lr_multiplier(900, W, total, ds) == pytest.approx(0.5)
    assert lr_multiplier(999, W, total, ds) == pytest.approx(1 / 200)
    assert lr_multiplier(1000, W, total, ds) == 0.0
    # before the budget controller has chosen T: warmup then flat
    assert lr_multiplier(5000, W, None, None) == 1.0


def test_decay_now_schedule():
    # resumed at step 1234 with --decay-now 300
    s, n = 1234, 300
    assert lr_multiplier(s, 100, s + n, s) == pytest.approx(1.0)
    assert lr_multiplier(s + 150, 100, s + n, s) == pytest.approx(0.5)
    assert lr_multiplier(s + n, 100, s + n, s) == 0.0


@pytest.mark.parametrize("price,table_T", [(2.39, 3.3e9), (2.69, 2.9e9), (2.99, 2.6e9)])
def test_budget_matches_plan_table(price, table_T):
    T = tokens_for_budget(7.5, price, 290_000, safety=0.97)
    # the plan's table is rounded and leaves out the 0.97 safety factor, so allow 5%
    assert abs(T - table_T) / table_T < 0.05, T
    assert T <= table_T * 1.0 + 1e8                    # with the safety factor we're at or below the table


def test_steps_for_budget_counts_time_already_spent():
    full = steps_for_budget(0, 0, 290_000, 524_288, 7.5, 2.69)
    late = steps_for_budget(50, 600, 290_000, 524_288, 7.5, 2.69)   # 10 min already gone
    assert full == int(tokens_for_budget(7.5, 2.69, 290_000) // 524_288)
    assert late < full


def test_shrink_only_when_over_budget():
    price, budget = 2.69, 7.5
    limit_s = budget / price * 3600 * 0.97
    # on track: unchanged
    assert shrink_total_steps(1000, 5000, 1000 * 1.8, 1.8, budget, price) == 5000
    # running slow (2.5 s/step): shrinks so the projection fits the limit
    new = shrink_total_steps(1000, 5000, 2500, 2.5, budget, price)
    assert new < 5000
    assert 2500 + (new - 1000) * 2.5 <= limit_s + 2.5
    # never grows
    assert shrink_total_steps(10, 20, 0, 0.1, budget, price) == 20
