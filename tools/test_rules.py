import unittest

from backend.detection_engine import DetectionEngine


class DetectionEngineTest(unittest.TestCase):
    def setUp(self):
        self.engine = DetectionEngine()

    def test_horn_immediate(self):
        result = self.engine.analyze(
            {
                "Vehicle horn, car horn, honking": 0.35,
                "Car": 0.10,
            },
            [
                {
                    "label": "Vehicle horn, car horn, honking",
                    "confidence": 35.0,
                }
            ],
            sensitivity=0.85,
        )
        self.assertTrue(result.alert_detected)
        self.assertTrue(result.dangerous)
        self.assertEqual(result.situation, "vehicle_horn")
        self.assertGreaterEqual(result.danger_score, 60)

    def test_siren_immediate(self):
        result = self.engine.analyze(
            {"Siren": 0.25},
            [{"label": "Siren", "confidence": 25.0}],
            sensitivity=0.85,
        )
        self.assertEqual(result.situation, "emergency_siren")
        self.assertEqual(result.color, "red")

    def test_baby_support_strong(self):
        result = self.engine.analyze(
            {
                "Baby cry, infant cry": 0.08,
                "Crying, sobbing": 0.62,
            },
            [{"label": "Crying, sobbing", "confidence": 62.0}],
            sensitivity=0.85,
        )
        self.assertEqual(result.situation, "baby_cry")

    def test_unknown(self):
        result = self.engine.analyze(
            {},
            [{"label": "Speech", "confidence": 80.0}],
            sensitivity=0.85,
        )
        self.assertFalse(result.alert_detected)

    def test_microwave_direct(self):
        result = self.engine.analyze(
            {"Microwave oven": 0.30},
            [{"label": "Microwave oven", "confidence": 30.0}],
            sensitivity=0.85,
        )
        self.assertEqual(result.situation, "microwave")


if __name__ == "__main__":
    unittest.main()
