import unittest

from scripts.smoke_test import run_smoke_test


class ModelExecutionTests(unittest.TestCase):
    def test_offline_cpu_forward(self):
        result = run_smoke_test()
        self.assertEqual(result["prediction_shapes"], [(1, 1, 4, 4)] * 3)
        self.assertEqual(result["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
