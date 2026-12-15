import unittest

import joblib
import numpy as np
from io import BytesIO

from model import BMI, HEIGHT, TARGET, SurveyFeatures, build_model
from train import demo_data


class ModelTests(unittest.TestCase):
    def test_feature_exclusions(self):
        data = demo_data()
        data["MAXWEIGHT_A"] = 200
        for field in ("PPSU", "PSTRAT", "WTFA_A", "HHX"):
            data[field] = 1
        data["id"] = data.index.astype(str)
        features = SurveyFeatures().fit_transform(data)
        self.assertEqual(list(features), [HEIGHT, "age", "region"])
        with_bmi = SurveyFeatures(True).fit_transform(data)
        self.assertIn("weight_proxy_lb", with_bmi)
        self.assertNotIn(TARGET, with_bmi)

    def test_round_trip(self):
        data = demo_data()
        target = data.pop(TARGET)
        pipeline = build_model().fit(data, target)
        sample = data.head().drop(columns=BMI).assign(region="new", HEIGHTTC_A=np.nan)
        buffer = BytesIO()
        joblib.dump(pipeline, buffer)
        buffer.seek(0)
        restored = joblib.load(buffer)
        np.testing.assert_allclose(restored.predict(sample), pipeline.predict(sample))


if __name__ == "__main__":
    unittest.main()
