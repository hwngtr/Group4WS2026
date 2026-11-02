import unittest

try:
    import torch
except ImportError:
    torch = None

from week06_recognition.week6_decode import greedy_decode_litbttr


@unittest.skipIf(torch is None, "Torch is not installed in this interpreter")
class LitBTTRGreedyAdapterTests(unittest.TestCase):
    def test_uses_official_encoder_decoder_interface_autoregressively(self):
        class Encoder:
            def __call__(self, image, image_mask):
                return image[:, 0, :, :1], image_mask[:, :, :1]

        class Decoder:
            def __init__(self):
                self.prefixes = []
                self.inference_mode = []

            def __call__(self, source, source_mask, target):
                prefix = target[0].tolist()
                self.prefixes.append(prefix)
                self.inference_mode.append(not torch.is_grad_enabled())
                logits = torch.zeros((1, len(prefix), 4))
                next_token = 2 if len(prefix) == 1 else 3
                logits[0, -1, next_token] = 1
                return logits

        class BTTR:
            def __init__(self):
                self.encoder = Encoder()
                self.decoder = Decoder()

        class LitBTTR:
            def __init__(self):
                self.bttr = BTTR()
                self.was_set_to_eval = False

            def eval(self):
                self.was_set_to_eval = True
                return self

        model = LitBTTR()
        image = torch.zeros((1, 1, 8, 8))
        image_mask = torch.zeros((1, 8, 8), dtype=torch.long)

        tokens = greedy_decode_litbttr(
            model,
            image,
            image_mask,
            start_token_id=1,
            end_token_id=3,
            max_steps=5,
        )

        self.assertEqual(tokens, [2])
        self.assertTrue(model.was_set_to_eval)
        self.assertEqual(model.bttr.decoder.prefixes, [[1], [1, 2]])
        self.assertEqual(model.bttr.decoder.inference_mode, [True, True])


if __name__ == "__main__":
    unittest.main()
