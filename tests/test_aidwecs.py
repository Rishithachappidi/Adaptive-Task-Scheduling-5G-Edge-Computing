import unittest

from aidwecs import ACTIONS, discretize_state, schedule_tasks


class SchedulerTests(unittest.TestCase):
    def test_discretization_keeps_heavy_workloads_in_the_last_bin(self):
        for load, expected in ((2e9, 0), (3e9, 1), (6e9, 2), (10e9, 2)):
            with self.subTest(load=load):
                tasks = [{"id": 1, "load": load, "deadline": 5000}]
                self.assertEqual(discretize_state(tasks), (1, expected))

    def test_zero_load_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "load"):
            schedule_tasks([{"id": 1, "load": 0, "deadline": 5000}], ACTIONS[1])

    def test_nonfinite_deadline_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "deadline"):
            schedule_tasks([{"id": 1, "load": 2e9, "deadline": float("inf")}], ACTIONS[1])

    def test_empty_schedule_has_no_energy_or_completions(self):
        self.assertEqual(schedule_tasks([], ACTIONS[1]), (0.0, 0.0, 0, []))


if __name__ == "__main__":
    unittest.main()
