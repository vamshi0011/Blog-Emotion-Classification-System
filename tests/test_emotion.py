import json
from pathlib import Path
import tempfile
import unittest
from emotion import ROOT, classify, terms, train


class EmotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train(ROOT / "examples.csv")

    def test_examples(self):
        for text, label in [
            ("I am happy and thrilled", "joy"),
            ("I feel lonely and sad", "sadness"),
            ("This made me furious", "anger"),
            ("I am worried and nervous", "fear"),
            ("I was surprised and stunned", "surprise"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(classify(text, self.model)["label"], label)

    def test_no_evidence(self):
        for text in [
            "",
            "123",
            "The train arrives at noon",
            "not happy",
            "I don’t feel happy",
        ]:
            self.assertEqual(classify(text, self.model)["label"], "uncertain")

    def test_negation_boundary(self):
        self.assertEqual(terms("not sad, HAPPY!"), ["not_sad", "happy"])

    def test_export(self):
        data = (ROOT / "web/model.js").read_text(encoding="utf-8")
        self.assertEqual(
            json.loads(data.removeprefix("const model = ").strip().removesuffix(";")),
            self.model,
        )

    def test_invalid_training_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            for data in [
                "word,class\nx,y",
                "label,text\njoy,happy",
                "label,text\njoy,\nfear,afraid",
            ]:
                path.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    train(path)

    def test_tied_scores(self):
        model = dict(self.model, centers={"a": {"happy": 1}, "b": {"happy": 1}})
        self.assertEqual(classify("happy", model)["label"], "uncertain")
