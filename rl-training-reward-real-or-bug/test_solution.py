import unittest

from solution import audit_episode, optimal_profit, ceiling_check


def step_reward(action, price):
    if action == 1:
        return -price
    if action == 2:
        return price
    return 0.0


class TestAuditEpisode(unittest.TestCase):
    def test_clean_ledger_has_no_problems(self):
        ledger = [
            {"t": 0, "state": 0.5, "in_amt": 0.0, "out_amt": 0.0, "start_state": 0.5},
            {"t": 1, "state": 0.75, "in_amt": 0.25, "out_amt": 0.0},
            {"t": 2, "state": 0.5, "in_amt": 0.0, "out_amt": 0.25},
        ]
        self.assertEqual(audit_episode(ledger), [])

    def test_out_of_bounds_state_is_flagged(self):
        ledger = [{"t": 0, "state": -0.25, "in_amt": 0.0, "out_amt": 0.25, "start_state": 0.0}]
        problems = audit_episode(ledger)
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0]["reason"], "out_of_bounds")

    def test_conservation_violation_is_flagged(self):
        ledger = [
            {"t": 0, "state": 0.5, "in_amt": 0.0, "out_amt": 0.0, "start_state": 0.5},
            {"t": 1, "state": 0.9, "in_amt": 0.25, "out_amt": 0.0},
        ]
        problems = audit_episode(ledger)
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0]["reason"], "conservation")


class TestOptimalProfit(unittest.TestCase):
    def test_matches_hand_computed_case(self):
        result = optimal_profit([10, 20], step_reward, levels=1, start_level=0)
        self.assertAlmostEqual(result, 10.0)

    def test_holding_is_better_when_prices_only_fall(self):
        result = optimal_profit([20, 10], step_reward, levels=1, start_level=0)
        self.assertAlmostEqual(result, 0.0)


class TestCeilingCheck(unittest.TestCase):
    def test_real_result_under_ceiling_passes(self):
        self.assertFalse(ceiling_check(10.1, ceiling=10.0))

    def test_impossible_result_over_ceiling_is_flagged(self):
        self.assertTrue(ceiling_check(20.0, ceiling=10.0))


if __name__ == "__main__":
    unittest.main()
