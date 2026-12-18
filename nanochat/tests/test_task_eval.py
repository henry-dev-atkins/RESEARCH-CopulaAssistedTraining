import unittest

from scripts.evaluate_tasks import choose_answer, validate_manifest


class TaskEvaluationTests(unittest.TestCase):
    def test_manifest_requires_unique_multiple_choice_tasks(self):
        manifest = {
            "format_version": 1,
            "suite": "local",
            "tokenizer": "gpt2",
            "tasks": [
                {"id": "one", "prompt": "Q", "choices": [" A", " B"], "answer": 1}
            ],
        }

        self.assertEqual(validate_manifest(manifest), manifest)

        invalid = {**manifest, "tasks": [manifest["tasks"][0], manifest["tasks"][0]]}
        with self.assertRaises(ValueError):
            validate_manifest(invalid)

    def test_manifest_rejects_invalid_answer_index(self):
        manifest = {
            "format_version": 1,
            "suite": "local",
            "tokenizer": "gpt2",
            "tasks": [{"id": "one", "prompt": "Q", "choices": [" A"], "answer": 1}],
        }

        with self.assertRaises(ValueError):
            validate_manifest(manifest)

    def test_choose_answer_returns_highest_log_likelihood(self):
        self.assertEqual(choose_answer([-3.0, -1.0, -2.0]), 1)


if __name__ == "__main__":
    unittest.main()
