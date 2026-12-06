import unittest
from starlette.testclient import TestClient

from app import app
from sentiment_engine import analyze_batch, analyze_review


class SentimentEngineTests(unittest.TestCase):
    def test_positive_review(self):
        res = analyze_review(
            "Absolutely amazing sound quality and super comfortable! Worth every penny."
        )
        self.assertEqual(res["sentiment"], "Positive")
        self.assertGreater(res["compound"], 0.4)
        self.assertAlmostEqual(
            sum(res["probabilities"].values()), 100.0, places=1
        )

    def test_negative_review(self):
        res = analyze_review(
            "Stopped working after two days. Terrible build quality and total waste of money."
        )
        self.assertEqual(res["sentiment"], "Negative")
        self.assertLess(res["compound"], -0.4)
        self.assertTrue(len(res["aspects"]) >= 1)

    def test_neutral_factual_review(self):
        res = analyze_review(
            "The package arrived on Tuesday in a standard cardboard box."
        )
        self.assertEqual(res["sentiment"], "Neutral")
        self.assertGreaterEqual(res["compound"], -0.16)
        self.assertLessEqual(res["compound"], 0.16)

    def test_negation_flips_polarity(self):
        pos = analyze_review("This charger is good and reliable.")
        neg = analyze_review("This charger is not good and not reliable.")
        self.assertEqual(pos["sentiment"], "Positive")
        self.assertEqual(neg["sentiment"], "Negative")

    def test_contrast_clause_handling(self):
        res = analyze_review(
            "Nice packaging, however the battery died quickly and the screen is defective."
        )
        self.assertEqual(res["sentiment"], "Negative")

    def test_batch_aggregation(self):
        batch = analyze_batch([
            {"text": "Fantastic quality, love it!", "product": "A"},
            {"text": "Broken on arrival, awful experience.", "product": "B"},
            {"text": "Delivered yesterday afternoon.", "product": "C"},
        ])
        self.assertEqual(batch["summary"]["total"], 3)
        self.assertEqual(batch["summary"]["counts"]["Positive"], 1)
        self.assertEqual(batch["summary"]["counts"]["Negative"], 1)
        self.assertEqual(batch["summary"]["counts"]["Neutral"], 1)


class ApiEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_and_home(self):
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("PulseLens", r_home.text)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

    def test_analyze_endpoint(self):
        resp = self.client.post(
            "/api/analyze",
            json={"text": "Great camera and fast delivery!", "product": "CamX", "rating": 5},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["sentiment"], "Positive")
        self.assertEqual(data["product"], "CamX")

    def test_samples_and_csv_upload(self):
        resp = self.client.get("/api/samples")
        self.assertEqual(resp.status_code, 200)
        self.assertGreaterEqual(resp.json()["summary"]["total"], 10)

        csv_bytes = b'product,rating,text\n"Widget",5,"Awesome and super reliable!"\n"Widget",1,"Horrible and broken."\n'
        upload_resp = self.client.post(
            "/api/analyze/batch",
            files={"file": ("test.csv", csv_bytes, "text/csv")},
        )
        self.assertEqual(upload_resp.status_code, 200)
        summary = upload_resp.json()["summary"]
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["counts"]["Positive"], 1)
        self.assertEqual(summary["counts"]["Negative"], 1)


if __name__ == "__main__":
    unittest.main()
