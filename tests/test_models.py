"""Offline integration checks with miniature, randomly initialized decoders."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "install the models extra")
class ModelTests(unittest.TestCase):
    def test_last_token_interventions(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
        from logical_convergence.hooks import (
            capture_heads, mlp_path, paired_margins, patch_heads, steer_residual, transplant_weights,
        )

        for config, decoder in [(LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM)]:
            with self.subTest(model=config.model_type), torch.inference_mode():
                torch.manual_seed(2)
                cfg = config(vocab_size=24, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
                model, donor = decoder(cfg).eval(), decoder(cfg).eval()
                heads = {0: [1, 3]}
                a = {"input_ids": torch.tensor([[3, 1, 2], [1, 7, 2]])}
                b = {"input_ids": torch.tensor([[4, 1, 2], [6, 7, 2]])}
                with capture_heads(model, heads) as cache:
                    model(**a)
                with mlp_path(model, 1) as path:
                    clean = model(**b).logits
                post = path["pre"] + path["update"]
                torch.testing.assert_close(model.lm_head(model.model.norm(post)), clean[:, -1])
                with patch_heads(model, heads, cache):
                    patched = model(**b).logits
                torch.testing.assert_close(clean[:, :-1], patched[:, :-1])
                m = paired_margins(model, heads, a, b, (3, 4))
                np.testing.assert_allclose(m[2], (patched[:, -1, 3] - patched[:, -1, 4]).numpy(),
                                           atol=1e-6)
                with mlp_path(model, 1, frozen=path["update"]), steer_residual(model, 1, post * 0):
                    torch.testing.assert_close(model(**b).logits, clean)
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    with transplant_weights(model, donor, heads):
                        model(**b)
                        raise RuntimeError("interrupted")
                torch.testing.assert_close(model(**b).logits, clean, rtol=0, atol=0)


@unittest.skipUnless(find_spec("sklearn"), "install the probes extra")
class ProbeTests(unittest.TestCase):
    def test_grouped_predictions_and_gate(self):
        from logical_convergence.readout import grouped_probe
        from logical_convergence.interventions import fit_gate, uncertainty_gate

        labels = np.tile(np.arange(3), 5)
        x = np.eye(3)[labels]
        pred = grouped_probe(x, labels, np.repeat(np.arange(5), 3))
        np.testing.assert_array_equal(pred, labels)
        gate = uncertainty_gate(x, *fit_gate(x, labels))
        self.assertGreater(gate[labels == 2].min(), gate[labels != 2].max())
