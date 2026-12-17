"""Causality, streaming, kinematics and checkpoint checks for the transformer."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
import numpy_lstm
import transformer
from transformer import DynamicsTransformer


def build(**options):
    torch.manual_seed(1)
    model = DynamicsTransformer(torch.zeros(5), torch.ones(5), torch.zeros(3), torch.ones(3),
                                **{'dim': 16, 'heads': 2, 'layers': 3, 'window': 20, **options})
    for block in model.blocks:  # enlarge outputs so that any leak is visible
        torch.nn.init.normal_(block.rate_out.weight, std=.5)
    return model.eval()


class TransformerChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.controls, self.initial = torch.randn(2, 60, 3), torch.randn(2, 5)

    @torch.no_grad()
    def test_future_commands_do_not_leak(self):
        model = build()
        base = model(self.controls, self.initial)
        changed = self.controls.clone()
        changed[:, 30:] *= -1
        other = model(changed, self.initial)
        torch.testing.assert_close(other[:, :31], base[:, :31], atol=1e-6, rtol=0)
        self.assertGreater((other[:, 31] - base[:, 31]).abs().max().item(), 1e-4)

    @torch.no_grad()
    def test_streaming_matches_parallel_beyond_window(self):
        model = build()
        memory, states = model.memory(self.initial), [self.initial]
        for t in range(60):
            state, memory = model.step(self.controls[:, t], memory)
            states.append(state)
        torch.testing.assert_close(torch.stack(states, 1), model(self.controls, self.initial), atol=2e-5, rtol=1e-5)

    def test_geometry_and_loss_match_numpy(self):
        rng = np.random.default_rng(3)
        target = rng.normal(size=(2, 50, 5)) * .05
        target[:, :, 3] += 8
        prediction = target + rng.normal(size=target.shape) * .02
        xy, heading, _ = numpy_lstm.geometry(target)
        txy, theading = transformer.geometry(torch.from_numpy(target))
        np.testing.assert_allclose(txy, xy, atol=1e-10)
        np.testing.assert_allclose(theading, heading, atol=1e-10)
        p = torch.from_numpy(prediction).requires_grad_()
        loss = transformer.trajectory_loss(p, txy, theading)
        loss.backward()
        expected, gradient = numpy_lstm.trajectory_loss_gradient(prediction, xy, heading)
        self.assertAlmostEqual(loss.item(), expected, places=10)
        np.testing.assert_allclose(p.grad, gradient, atol=1e-10)

    @torch.no_grad()
    def test_checkpoint_roundtrip(self):
        model = build()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            model.save(path, {'purpose': 'test'})
            restored, metadata = DynamicsTransformer.load(path)
        torch.testing.assert_close(restored(self.controls, self.initial), model(self.controls, self.initial))
        self.assertEqual(metadata['purpose'], 'test')


if __name__ == '__main__':
    unittest.main()
