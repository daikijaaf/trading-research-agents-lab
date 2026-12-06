import unittest

from trading_agents_lab.config import DEFAULT_CONFIG, load_config


class TestConfig(unittest.TestCase):
    def test_defaults_are_valid(self):
        cfg = load_config(None)
        self.assertEqual(cfg["universe"], DEFAULT_CONFIG["universe"])

    def test_override_merges_deeply(self):
        cfg = load_config(None, {"thresholds": {"buy": 2.5}})
        self.assertEqual(cfg["thresholds"]["buy"], 2.5)
        self.assertEqual(cfg["thresholds"]["sell"],
                         DEFAULT_CONFIG["thresholds"]["sell"])

    def test_invalid_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            load_config(None, {"thresholds": {"buy": -1.0}})

    def test_both_researchers_disabled_rejected(self):
        with self.assertRaises(ValueError):
            load_config(None, {"committee": {"agents": {"bull": False,
                                                        "bear": False}}})

    def test_bad_fraction_order_rejected(self):
        with self.assertRaises(ValueError):
            load_config(None, {"risk": {"base_position_fraction": 0.9}})

    def test_zero_rounds_rejected(self):
        with self.assertRaises(ValueError):
            load_config(None, {"committee": {"debate_rounds": 0}})


if __name__ == "__main__":
    unittest.main()
