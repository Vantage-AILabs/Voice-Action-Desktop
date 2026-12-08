import unittest

from src.verifier.task_support import task_support


def rows(split, n):
    return [
        {"request_id": f"{split}-{label}-{i}",
         "family_id": f"{split}-{label}-{i % 30}", "y_task": label}
        for label in (0, 1) for i in range(n)
    ]


class SupportTests(unittest.TestCase):
    def test_counts_and_family_separation(self):
        reserve, temp, policy = rows("r", 100), rows("t", 50), rows("p", 50)
        self.assertTrue(task_support(reserve, temp, policy)["supported"])
        self.assertFalse(task_support(reserve, temp, policy[:-1])["supported"])
        policy[0]["family_id"] = temp[0]["family_id"]
        with self.assertRaisesRegex(ValueError, "Family crosses"):
            task_support(reserve, temp, policy)
