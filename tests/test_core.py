import unittest
from pathlib import Path

import numpy as np

from dico_nli.analysis.decode import decode
from dico_nli.analysis.links import link_reverses
from dico_nli.data import DEFAULT_ROOT, LABELS, read_rows, split_path
from dico_nli.models import swap_augment


class Core(unittest.TestCase):
    def test_link_reverses_mutual(self):
        rows = [dict(pair_id="p", text1="a", text2="b"), dict(pair_id="p", text1="b", text2="a"),
                dict(pair_id="q", text1="x", text2="y")]
        self.assertEqual(link_reverses(rows), [1, 0, -1])

    def test_swap_augment_skips_existing(self):
        a, b, y = swap_augment(["a", "b", "c"], ["b", "a", "d"], ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"])
        self.assertEqual(list(zip(a, b, y))[3:], [("d", "c", "NEGATIVE_OTHER")])

    def test_joint_decode_is_compatible(self):
        classes = list(LABELS)
        p = np.array([[.1, .5, .3, .1], [.1, .45, .4, .05]])  # both look FORWARD
        out = decode(p, classes, [1, 0], joint=True)
        self.assertEqual(out, ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"])

    def test_struct_forces_negative_on_unlinked(self):
        p = np.full((3, 4), .25)
        out = decode(p, list(LABELS), [1, 0, -1], joint=True, struct=True)
        self.assertEqual(out[2], "NEGATIVE_OTHER")
        self.assertNotIn("NEGATIVE_OTHER", out[:2])

    @unittest.skipUnless(split_path(DEFAULT_ROOT, "dev", 1, "reference").exists(), "task data absent")
    def test_links_match_official_reference(self):
        rows = read_rows(split_path(DEFAULT_ROOT, "dev", 4, "reference"))
        idx = {r["instance_id"]: i for i, r in enumerate(rows)}
        want = [idx[r["reverse_pair_id"]] if r["reverse_pair_id"] else -1 for r in rows]
        self.assertEqual(link_reverses(rows), want)


if __name__ == "__main__":
    unittest.main()
