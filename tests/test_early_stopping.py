"""Early stopping: patience, improvement threshold, and resume semantics."""
import unittest

from src.early_stopping import EarlyStopping


class EarlyStoppingTests(unittest.TestCase):
    def test_stops_after_exact_patience(self):
        tracker = EarlyStopping(patience=3, min_delta=0.001)
        self.assertEqual(tracker.step(3.0), (True, False))
        self.assertEqual(tracker.step(2.9995), (False, False))
        self.assertEqual(tracker.step(2.9994), (False, False))
        self.assertEqual(tracker.step(2.9993), (False, True))
        self.assertEqual(tracker.bad_epochs, 3)
        self.assertEqual(tracker.best, 3.0)

    def test_improvement_resets_counter(self):
        tracker = EarlyStopping(patience=2, min_delta=0.001)
        tracker.step(3.0)
        self.assertEqual(tracker.step(3.0001), (False, False))
        self.assertEqual(tracker.bad_epochs, 1)
        self.assertEqual(tracker.step(2.9), (True, False))
        self.assertEqual(tracker.bad_epochs, 0)
        self.assertEqual(tracker.best, 2.9)

    def test_resume_counter_is_not_reset(self):
        original = EarlyStopping(patience=3, min_delta=0.001)
        original.step(2.0)
        original.step(2.1)
        original.step(2.2)
        resumed = EarlyStopping(
            patience=3, min_delta=0.001,
            best=original.best, bad_epochs=original.bad_epochs,
        )
        self.assertEqual(resumed.step(2.3), (False, True))

    def test_disabled_preserves_old_checkpoint_selection(self):
        tracker = EarlyStopping()
        self.assertEqual(tracker.step(3.0), (True, False))
        for _ in range(100):
            self.assertEqual(tracker.step(3.0), (False, False))
        self.assertEqual(tracker.step(2.99), (True, False))

    def test_invalid_parameters(self):
        for kw in ({"patience": -1}, {"min_delta": -0.1}, {"min_delta": float("nan")}):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    EarlyStopping(**kw)
        with self.assertRaises(ValueError):
            EarlyStopping(patience=2).step(float("nan"))


if __name__ == "__main__":
    unittest.main()
