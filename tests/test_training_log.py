import argparse
import unittest

from utils.training_log import add_logging_arguments, format_epoch_summary


class LoggingArgumentsTest(unittest.TestCase):
    def test_noisy_outputs_are_disabled_by_default(self):
        parser = argparse.ArgumentParser()
        add_logging_arguments(parser)

        args = parser.parse_args([])

        self.assertFalse(args.show_progress)
        self.assertFalse(args.verbose_metrics)
        self.assertEqual(args.save_ca_vis_every, 0)
        self.assertEqual(args.log_grads_every, 0)
        self.assertEqual(args.topk_test_every, 0)
        self.assertEqual(args.topk_test_k, 20)


class EpochSummaryTest(unittest.TestCase):
    def test_summary_reports_only_pmae_metrics(self):
        train_metrics = {"train_loss": 1.23456, "pmae_total": 0.55}
        test_metrics = {
            "test_loss": 0.98765,
            "pmae_total": 0.42,
            "pmae_calories": 0.10,
            "pmae_mass": 0.20,
            "pmae_fat": 0.30,
            "pmae_carb": 0.40,
            "pmae_protein": 0.50,
        }

        lines = format_epoch_summary(
            epoch=2,
            total_epochs=150,
            train_metrics=train_metrics,
            test_metrics=test_metrics,
            best_pmae=0.40,
        )

        self.assertEqual(len(lines), 2)
        self.assertEqual(
            lines[0],
            "Epoch 3/150 | train_pmae=55.00% | test_pmae=42.00% | best_pmae=40.00%",
        )
        self.assertEqual(
            lines[1],
            "Targets | cal=10.00% | mass=20.00% | fat=30.00% | "
            "carb=40.00% | protein=50.00%",
        )


if __name__ == "__main__":
    unittest.main()
