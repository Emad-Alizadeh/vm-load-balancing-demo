"""Small deterministic tests: objective, fairness, and output integrity."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from run_reference import objective, run, verify_schedule


class TestDemo(unittest.TestCase):
    def test_setup_times_and_vm_delimiters(self):
        process = np.array([[3, 10], [4, 9], [6, 5]])
        setup = np.zeros((2, 3, 3), dtype=int)
        setup[0, 0, 1] = 2
        # Order: Task 1, Task 2, delimiter, Task 3.
        result, rows = objective(np.array([.1, .2, .4, .3]), process, setup, True)
        self.assertEqual(result, 9)
        self.assertEqual(rows, [(1, 1, 1, 0, 3), (1, 2, 2, 5, 9), (2, 1, 3, 0, 5)])
        verify_schedule(rows, result, process, setup)

    def test_ties_and_empty_machine(self):
        process = np.array([[3, 10], [4, 9]])
        setup = np.zeros((2, 2, 2), dtype=int)
        result, rows = objective(np.zeros(3), process, setup, True)
        self.assertEqual(result, 7)
        self.assertEqual(rows, [(1, 1, 1, 0, 3), (1, 2, 2, 3, 7)])

    def test_seed_and_exact_budget(self):
        # 351 cuts different algorithm generations at different stages.
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            x = run(Path(a), 351, [11, 29], False)
            y = run(Path(b), 351, [11, 29], False)
            self.assertTrue(np.array_equal(x, y))
            self.assertEqual(x.shape, (3, 2, 351))
            self.assertTrue(np.all(x[:, :, :50] == x[0, :, :50]))
            self.assertTrue(np.all(np.diff(x, axis=2) <= 0))
            with (Path(a) / "trials.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(int(r["evaluations"]) == 351 for r in rows))


if __name__ == "__main__":
    unittest.main()
