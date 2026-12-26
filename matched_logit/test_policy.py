"""CPU checks for policy masking, replay and the optional score gradient."""

import unittest

import torch

from .config import tiny_architecture
from .model import HST
from .policy import AdjacentScorer
from .train import Trainer


class PolicyTest(unittest.TestCase):
    def test_forced_and_padding_do_not_contribute_to_log_probability(self):
        torch.manual_seed(7)
        scorer = AdjacentScorer(4, 3)
        valid = torch.tensor([[True, True, True, True, False]])
        examples = torch.tensor([[0, 0, 1, 1, -1]])
        policy = scorer(torch.randn(1, 5, 4), valid, examples)
        starts = policy.sample(uniforms=torch.full_like(policy.q, 0.5))
        self.assertTrue(starts[0, 0] and starts[0, 2])
        self.assertFalse(starts[0, 4])
        active = torch.tensor([[False, True, False, True, False]])
        reference = torch.distributions.Bernoulli(logits=policy.z[active])
        expected = reference.log_prob(starts[active].double()).sum()
        torch.testing.assert_close(policy.score(starts), expected)
        (grad,) = torch.autograd.grad(policy.score(starts), policy.z)
        torch.testing.assert_close(grad[~active], torch.zeros_like(grad[~active]))

    def test_replay_updates_only_the_scorer_gradient(self):
        # Compare the same microbatch before any parameter update.
        records = []
        for enabled in (False, True):
            torch.manual_seed(11)
            net = HST(tiny_architecture())
            trainer = Trainer(net, parser_seed=3, rf_enabled=enabled)
            x = torch.arange(net.cfg.max_seq_len).unsqueeze(0)
            output, _ = trainer.microbatch(x)
            records.append(
                (
                    output.actions,
                    output.ce.detach(),
                    net.embedding.weight.grad,
                    net.parser.output_proj.weight.grad,
                )
            )
        for a, b in zip(records[0][:3], records[1][:3]):
            torch.testing.assert_close(a, b)
        self.assertFalse(torch.equal(records[0][3], records[1][3]))


if __name__ == "__main__":
    unittest.main()
