# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.moe.moe import (
    _microbatch_load_balance_local_stats,
    _MicrobatchLoadBalanceLoss,
)


def _reference_loss(scores_TE, routing_map_TE, padding_mask_T, top_k):
    """Eager objective: provided map + F.normalize, or unbiased top-k + sum + 1e-20."""
    if top_k is None:
        probs_TE = F.normalize(scores_TE, p=1, dim=-1)
        selected_TE = routing_map_TE
    else:
        probs_TE = scores_TE / (scores_TE.sum(dim=-1, keepdim=True) + 1e-20)
        ids_TK = probs_TE.topk(top_k, dim=-1, sorted=False).indices
        selected_TE = torch.zeros_like(routing_map_TE).scatter_(-1, ids_TK, True)
    if padding_mask_T is not None:
        valid_T1 = ~padding_mask_T.unsqueeze(-1)
        probs_TE = probs_TE * valid_T1
        if top_k is not None:
            selected_TE = selected_TE & valid_T1
    counts_E = selected_TE.to(scores_TE.dtype).sum(dim=0)
    f_E = F.normalize(counts_E, p=1, dim=0) * scores_TE.size(-1)
    return (f_E * probs_TE.sum(dim=0)).sum()


def _inputs(tokens, experts, top_k, *, padding, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scores_TE = torch.randn(
        tokens, experts, device="cuda", generator=generator
    ).sigmoid()
    ids_TK = torch.topk(scores_TE, k=top_k, dim=-1, sorted=False).indices
    routing_map_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
        -1, ids_TK, True
    )
    padding_mask_T = None
    if padding:
        padding_mask_T = torch.arange(tokens, device="cuda") % 7 == 0
        routing_map_TE = routing_map_TE & ~padding_mask_T.unsqueeze(-1)
    return scores_TE, routing_map_TE, padding_mask_T


def _loss_and_grad(fn, scores_TE, *args, upstream=1e-5):
    scores_TE = scores_TE.detach().clone().requires_grad_(True)
    loss = fn(scores_TE, *args)
    upstream_t = torch.tensor(upstream, device=scores_TE.device, dtype=loss.dtype)
    (grad_TE,) = torch.autograd.grad(loss, scores_TE, upstream_t)
    return loss.detach(), grad_TE


def _rel(actual, expected):
    actual, expected = actual.double(), expected.double()
    return ((actual - expected).norm() / expected.norm()).item()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestMoEAuxLossLocalCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_local_stats_match_eager(self):
        """The sharded-stream path's local statistics, both objectives. Tied
        scores check that the compiled top-k rounds and the eager stable sort
        select the same (lowest-index) experts."""
        for top_k, ties in ((None, False), (8, False), (8, True)):
            with self.subTest(top_k=top_k, ties=ties):
                scores_TE, routing_map_TE, padding_mask_T = _inputs(
                    128, 64, 8, padding=True
                )
                if ties:
                    scores_TE = (scores_TE * 4).floor() / 4 + 0.125
                scores_TE.requires_grad_(True)
                grad_prob_sums_E = torch.randn(64, device="cuda")
                results = []
                for regions in ([], ["moe_aux_loss"]):
                    LocalCompileConfig(regions=regions).apply()
                    counts_E, prob_sums_E = _microbatch_load_balance_local_stats(
                        scores_TE, routing_map_TE, padding_mask_T, top_k
                    )
                    (grad_TE,) = torch.autograd.grad(
                        prob_sums_E, scores_TE, grad_prob_sums_E
                    )
                    results.append((counts_E, prob_sums_E, grad_TE))
                (eager_c, eager_p, eager_g), (comp_c, comp_p, comp_g) = results
                torch.testing.assert_close(comp_c, eager_c, rtol=0, atol=0)
                torch.testing.assert_close(comp_p, eager_p, rtol=1e-6, atol=1e-5)
                torch.testing.assert_close(comp_g, eager_g, rtol=1e-5, atol=1e-6)

    def test_fused_loss_matches_fp64_reference(self):
        """Loss and score gradient of the fused regions, eager and compiled, vs an
        FP64 reference: production geometry, a T that is not a multiple of the
        partial count, and odd E; both objectives, with and without padding.
        Tiny scores put row sums below the 1e-12 clamp and the 1e-20 offset."""
        for tokens, experts, scale in (
            (4096, 256, 1.0),
            (4097, 256, 1.0),
            (33, 129, 1.0),
            (4096, 256, 1e-18),
            (33, 129, 1e-24),
        ):
            for top_k in (None, 8):
                for padding in (False, True):
                    with self.subTest(
                        tokens=tokens,
                        experts=experts,
                        scale=scale,
                        top_k=top_k,
                        padding=padding,
                    ):
                        scores_TE, routing_map_TE, padding_mask_T = _inputs(
                            tokens, experts, 8, padding=padding
                        )
                        scores_TE = scores_TE * scale
                        args = (routing_map_TE, padding_mask_T, top_k)
                        # Each subtest is a new signature; production has a
                        # handful per process (see test_fused_loss_graphs_are_reused).
                        torch._dynamo.reset()
                        ref_loss, ref_grad = _loss_and_grad(
                            _reference_loss, scores_TE.double(), *args
                        )
                        LocalCompileConfig().apply()
                        eager_loss, eager_grad = _loss_and_grad(
                            _MicrobatchLoadBalanceLoss.apply, scores_TE, *args
                        )
                        LocalCompileConfig(regions=["moe_aux_loss"]).apply()
                        comp_loss, comp_grad = _loss_and_grad(
                            _MicrobatchLoadBalanceLoss.apply, scores_TE, *args
                        )
                        # FP32 eager is ~1e-6 (grad) and ~5e-8 (loss) from FP64;
                        # compiled reorders reductions, so allow 2x headroom.
                        for name, loss, grad in (
                            ("eager", eager_loss, eager_grad),
                            ("compiled", comp_loss, comp_grad),
                        ):
                            self.assertLess(
                                _rel(loss, ref_loss), 1e-6, f"{name} loss vs FP64"
                            )
                            self.assertLess(
                                _rel(grad, ref_grad), 2e-6, f"{name} grad vs FP64"
                            )

    def test_fused_loss_normalize_clamp_boundary(self):
        """F.normalize's clamp: rows at and below the 1e-12 norm pass no
        gradient through the norm, rows above it do; zero scores have sign 0."""
        scores_TE = torch.zeros(9, 64, device="cuda")
        scores_TE[0, 0] = 1e-12
        scores_TE[1, :2] = 1e-13
        scores_TE[2] = torch.rand(64, device="cuda")
        scores_TE[3, 5] = 2e-12
        routing_map_TE = torch.zeros_like(scores_TE, dtype=torch.bool)
        routing_map_TE[:, :8] = True
        args = (routing_map_TE, None, None)
        ref_loss, ref_grad = _loss_and_grad(_reference_loss, scores_TE, *args)
        for regions in ([], ["moe_aux_loss"]):
            with self.subTest(regions=regions):
                LocalCompileConfig(regions=regions).apply()
                loss, grad = _loss_and_grad(
                    _MicrobatchLoadBalanceLoss.apply, scores_TE, *args
                )
                torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=0)
                torch.testing.assert_close(grad, ref_grad, rtol=1e-5, atol=1e-12)

    def test_fused_loss_cuda_graph_replay_matches_eager_launch(self):
        """The regions (programmatic dependent launch on) replay bitwise under a
        CUDA graph capture, as with accelerator graphs in training."""
        LocalCompileConfig(regions=["moe_aux_loss"]).apply()
        scores_TE, routing_map_TE, padding_mask_T = _inputs(4096, 256, 8, padding=True)
        args = (routing_map_TE, padding_mask_T, 8)
        expected_loss, expected_grad = _loss_and_grad(
            _MicrobatchLoadBalanceLoss.apply, scores_TE, *args
        )
        leaf_TE = scores_TE.clone().requires_grad_(True)
        upstream = torch.tensor(1e-5, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                (grad_TE,) = torch.autograd.grad(
                    _MicrobatchLoadBalanceLoss.apply(leaf_TE, *args), leaf_TE, upstream
                )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                loss = _MicrobatchLoadBalanceLoss.apply(leaf_TE, *args)
                (grad_TE,) = torch.autograd.grad(loss, leaf_TE, upstream)
        torch.cuda.current_stream().wait_stream(stream)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
            torch.testing.assert_close(grad_TE, expected_grad, rtol=0, atol=0)

    def test_fused_loss_graphs_are_reused(self):
        """One forward and one backward graph per signature: a no_grad call
        (validation) reuses the training forward graph."""
        LocalCompileConfig(regions=["moe_aux_loss"]).apply()
        torch._dynamo.reset()
        counters.clear()
        scores_TE, routing_map_TE, _ = _inputs(4096, 256, 8, padding=False)
        for _ in range(3):
            _loss_and_grad(
                _MicrobatchLoadBalanceLoss.apply, scores_TE, routing_map_TE, None, 8
            )
        with torch.no_grad():
            _MicrobatchLoadBalanceLoss.apply(scores_TE, routing_map_TE, None, 8)
        self.assertEqual(counters["stats"]["unique_graphs"], 2)


if __name__ == "__main__":
    unittest.main()
