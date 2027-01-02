import unittest

import yaml

from near_duplicates import REFUSE, closest, similarity


def load(name):
    with open(name) as f:
        return yaml.safe_load(f)["cases"]


class NearDuplicates(unittest.TestCase):
    def test_catches_the_copy_that_got_through(self):
        seen = load("eval-set.yaml") + load("gate-dev-cases.yaml")
        refused = {c["id"]: closest(c, seen)[1]["id"] for c in load("gate-held-out-cases.yaml")
                   if closest(c, seen)[0] >= REFUSE}
        self.assertEqual(refused, {"h-r-soluble": "ask-dissolve"})

    def test_case_and_punctuation_do_not_hide_a_copy(self):
        self.assertEqual(similarity("Dock this ligand, please!", "dock this ligand please"), 1.0)

    def test_different_questions_are_allowed(self):
        self.assertLess(similarity("Dock this ligand into EGFR", "What does ADMET stand for?"), REFUSE)


if __name__ == "__main__":
    unittest.main()
