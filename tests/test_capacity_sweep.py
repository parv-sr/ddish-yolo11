"""Capacity sweep control tests (no model download required)."""
import unittest
from pathlib import Path
from scripts.run_capacity_sweep import SIZES, commands

class CapacitySweepTests(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(SIZES, ("m", "l", "x"))
        with self.assertRaises(ValueError):
            commands("n", Path("runs/test"))

    def test_protocol(self):
        for size in SIZES:
            with self.subTest(size=size):
                command = commands(size, Path("runs/test"))["train"]
                for option, expected in (
                    ("--model", "classifier_transfer"),
                    ("--size", size), ("--epochs", "50"),
                    ("--batch-size", "8"), ("--lr", "1e-4"),
                    ("--split", "random"),
                ):
                    self.assertEqual(command[command.index(option) + 1], expected)
                self.assertIn("--p2-detection", command)
                self.assertIn("--geom-augment", command)

    def test_resume_and_evaluation(self):
        self.assertIn("--resume", commands("m", Path("runs/test"), resume=True)["train"])
        for checkpoint in ("best", "last"):
            cmd = commands("x", Path("runs/test"))[f"evaluate_{checkpoint}"]
            self.assertEqual(cmd[cmd.index("--batch-size") + 1], "1")
            self.assertEqual(cmd[cmd.index("--split") + 1], "random")
            self.assertEqual(cmd[cmd.index("--conf") + 1], "0.001")
            self.assertEqual(cmd[cmd.index("--max-det") + 1], "300")

if __name__ == "__main__":
    unittest.main()
