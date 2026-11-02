import unittest

from week06_recognition.week6_decode import greedy_decode, greedy_decode_batch, greedy_decode_autoregressive


class GreedyDecodeTests(unittest.TestCase):
    def test_emits_argmax_tokens_and_stops_before_end_token(self):
        logits = [
            [0.1, 0.8, 0.1, 0.0],
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.7],
            [0.1, 0.1, 0.8, 0.0],
        ]

        self.assertEqual(greedy_decode(logits, end_token_id=3), [1, 0])

    def test_end_token_at_first_step_returns_empty_sequence(self):
        self.assertEqual(greedy_decode([[0.1, 0.9]], end_token_id=1), [])

    def test_max_steps_truncates_when_end_token_is_missing(self):
        logits = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]]

        self.assertEqual(greedy_decode(logits, end_token_id=2, max_steps=2), [1, 0])

    def test_ties_choose_the_lowest_token_id(self):
        self.assertEqual(greedy_decode([[1.0, 1.0, 0.0]], end_token_id=2), [0])

    def test_batch_stops_each_sequence_independently(self):
        logits = [
            [[0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.7, 0.2, 0.1]],
            [[0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1]],
        ]

        self.assertEqual(
            greedy_decode_batch(logits, end_token_id=2),
            [[1], [],],
        )


    def test_autoregressive_decoder_passes_prefix_and_stops_at_end(self):
        prefixes = []

        def next_logits(prefix):
            prefixes.append(tuple(prefix))
            if len(prefix) == 1:
                return [0.0, 0.1, 0.9, 0.0]
            return [0.0, 0.0, 0.0, 1.0]

        tokens = greedy_decode_autoregressive(
            next_logits, start_token_id=1, end_token_id=3, max_steps=5
        )

        self.assertEqual(tokens, [2])
        self.assertEqual(prefixes, [(1,), (1, 2)])

    def test_autoregressive_decoder_honors_max_steps(self):
        prefixes = []

        def next_logits(prefix):
            prefixes.append(tuple(prefix))
            return [0.0, 1.0, 0.0]

        tokens = greedy_decode_autoregressive(
            next_logits, start_token_id=0, end_token_id=2, max_steps=3
        )

        self.assertEqual(tokens, [1, 1, 1])
        self.assertEqual(prefixes, [(0,), (0, 1), (0, 1, 1)])

    def test_rejects_invalid_shapes_and_negative_limits(self):
        with self.assertRaisesRegex(ValueError, "2D"):
            greedy_decode([[[0.1, 0.9]]], end_token_id=1)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            greedy_decode([[0.1, 0.9]], end_token_id=1, max_steps=-1)


if __name__ == "__main__":
    unittest.main()
