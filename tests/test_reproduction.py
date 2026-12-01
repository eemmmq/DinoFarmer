"""Protocol checks that do not require data downloads or a GPU."""
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from reproduction.__main__ import FORMAT, RANKS, completed_checkpoint, select_rank, write_json
from reproduction.data import CASES, rows_for, sha256


class ProtocolTest(unittest.TestCase):
    def test_manifest_membership_is_disjoint(self):
        for case in CASES:
            with self.subTest(case=case):
                splits = [rows_for(case, split) for split in ("train", "val", "test")]
                images = [image for rows in splits for image, _ in rows]
                self.assertEqual(len(images), len(set(images)))

    def test_rank_selection_uses_validation_and_breaks_ties(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for rank in RANKS:
                run = root / f"r{rank}"
                run.mkdir()
                config = {
                    "format": FORMAT, "case": "fgfd", "rank": rank, "epochs": 50,
                    "variant": "full", "selection_metric": "IoU", "selection_split": "val",
                }
                ckpt = run / "best.pt"
                torch.save({
                    "config": config,
                    "val": {"IoU": 0.8 if rank in (2, 4) else 0.6},
                }, ckpt)
                write_json(run / "config.json", config)
                write_json(run / "completed.json", {
                    "format": FORMAT, "epochs": 50, "best_sha256": sha256(ckpt),
                })
                write_json(run / "test.json", {"IoU": rank / 16})
            with redirect_stdout(StringIO()) as output:
                select_rank(Namespace(case="fgfd", runs=root))
            self.assertEqual(output.getvalue().strip(), str(root / "r2" / "best.pt"))
            changed = root / "r16" / "best.pt"
            torch.save({}, changed)
            with self.assertRaises(ValueError):
                completed_checkpoint(changed, {"epochs": 50})


if __name__ == "__main__":
    unittest.main()
