"""Basic data cleaning, validation, and artifact tests."""
import unittest
import pandas as pd
from src.data_preprocessing import clean_data
from src.prediction import predict_customer, load_model


class ProjectTests(unittest.TestCase):
    def test_cleaning_drops_id_converts_target_and_total(self):
        raw = pd.DataFrame({"customerID": ["x", "y"], "Churn": ["No", "Yes"],
                            "TotalCharges": [" ", "20"], "tenure": [0, 1]})
        clean = clean_data(raw)
        self.assertNotIn("customerID", clean)
        self.assertEqual(clean.Churn.tolist(), [0, 1])
        self.assertTrue(pd.isna(clean.TotalCharges.iloc[0]))
        self.assertEqual(clean.TotalCharges.iloc[1], 20)

    def test_invalid_prediction_input_fails_safely(self):
        with self.assertRaises(ValueError):
            predict_customer({})

    def test_model_loading_reports_missing_artifact(self):
        with self.assertRaises(FileNotFoundError):
            load_model("missing-model.joblib")

    def test_valid_inference_after_training(self):
        model = load_model()
        # A representative real input row avoids relying on synthetic category values.
        from src.data_preprocessing import load_data
        row = load_data().drop(columns="Churn").iloc[0].to_dict()
        result = predict_customer(row, model=model)
        self.assertIn(result["prediction"], {"Churn", "Retain"})
        self.assertGreaterEqual(result["probability"], 0)
        self.assertLessEqual(result["probability"], 1)


if __name__ == "__main__":
    unittest.main()
