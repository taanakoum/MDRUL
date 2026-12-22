"""Guide 15.1, split integrity: no tool, alias or physical group is shared by any two roles, and no source is either."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/hmm_model")]
sys.dont_write_bytecode = True
from data.provenance import check_roles, crossing, split_groups  # noqa: E402
from data.release import Release, folds, inputs  # noqa: E402
from wp09.train import roles_split  # noqa: E402

COHORTS = (("nonastreda", "release"), ("nonastreda", "wear110"), ("matwi", "release"))


def roles(dataset, cohort):
    """Every role of every fold, assigned by the pinned WP09 rule."""
    for k, fold in enumerate(folds(dataset, cohort)):
        for r in range(4):
            s = roles_split(dataset, k, fold, f"inner{r}")
            yield s["fit"], s["monitor"], s["predict"], fold["test"]


class SplitIntegrity(unittest.TestCase):
    def test_every_role_of_every_fold_is_disjoint(self):
        for dataset, cohort in COHORTS:
            group = split_groups(dataset)
            for fit, monitor, validation, test in roles(dataset, cohort):
                check_roles(fit, monitor, validation, test, group)
                self.assertEqual(len(monitor), 1)

    def test_leave_one_tool_out_uses_nine_tools_and_tests_each_once(self):
        f = folds("nonastreda", "wear110")
        self.assertEqual(sorted(u for x in f for u in x["test"]), sorted(inputs("nonastreda", "wear110")))
        for fit, monitor, validation, test in roles("nonastreda", "wear110"):
            self.assertEqual((len(fit), len(monitor), len(validation), len(test)), (7, 1, 1, 1))

    def test_shared_tool_alias_and_unknown_tool_are_caught(self):
        group = dict(T1="T1", T2="T2", T3="T3", T3b="T3")
        check_roles(["T1"], ["T2"], ["T3", "T3b"], [], group)
        for bad in ((["T1"], ["T2"], ["T3"], ["T1"]), (["T1", "T3b"], ["T2"], ["T3"], []), (["T9"], [], [], [])):
            with self.assertRaises(ValueError):
                check_roles(*bad, group)

    def test_both_inserts_of_set17_share_one_group(self):
        self.assertEqual(Release().read("matwi/physical-context.json")["Set17"]["insert_count"], 2)
        self.assertEqual([u for u, g in split_groups("matwi").items() if g == "Set17"], ["Set17"])

    def test_no_recording_or_photo_crosses_groups_in_any_cohort(self):
        for dataset, cohort in COHORTS:
            group = split_groups(dataset)
            rows = [(e["source_hash"], group[u], e["event_id"]) for u, g in inputs(dataset, cohort).items() for e in g
                    if e["source_hash"]]
            self.assertEqual(crossing(rows), {})
            self.assertEqual(len({r[0] for r in rows}), len(rows), "a source is delivered twice")

    def test_a_planted_copy_is_caught(self):
        found = crossing([("a", "T1", "x"), ("a", "T2", "y"), ("b", "T1", "z"), ("b", "T1", "w")])
        self.assertEqual(found, {"a": [("T1", "x"), ("T2", "y")]})


if __name__ == "__main__":
    unittest.main()
