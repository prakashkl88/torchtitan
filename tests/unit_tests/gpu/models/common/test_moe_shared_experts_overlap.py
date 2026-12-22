# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Overlapped shared experts against sequential execution on real MoE layers."""

import copy
import unittest

import torch

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.moe import MoE
from torchtitan.models.deepseek_v3 import build_model_config as build_deepseek_v3
from torchtitan.models.kimi_k3 import build_model_config as build_kimi_k3


def _build_moe(build_model_config, *, overlap: bool) -> MoE:
    """Build the first shared-expert MoE of a debug model in BF16 on CUDA."""
    model = build_model_config("debugmodel", parallelism=ParallelismConfig())
    config = next(
        copy.deepcopy(moe)
        for _, moe, _, _ in model.traverse(MoE.Config)
        if moe.shared_experts is not None
    )
    config.overlap_shared_experts = overlap
    with torch.device("meta"):
        module = config.build()
    device = torch.device("cuda", torch.cuda.current_device())
    module = module.to(dtype=torch.bfloat16).to_empty(device=device)
    torch.manual_seed(0)
    module.init_states(buffer_device=device)
    return module


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSharedExpertsOverlap(unittest.TestCase):
    def test_matches_sequential_bitwise(self):
        """Overlap keeps the autograd graph and order, so results are bitwise
        equal, in training and no-grad eval, for every MoE forward."""
        for build_model_config in (build_deepseek_v3, build_kimi_k3):
            with self.subTest(model=build_model_config.__module__):
                sequential = _build_moe(build_model_config, overlap=False)
                overlapped = _build_moe(build_model_config, overlap=True)
                overlapped.load_state_dict(sequential.state_dict())
                dim = sequential.shared_experts.w13.in_features
                data_TD = torch.randn(256, dim, device="cuda", dtype=torch.bfloat16)
                denominator = torch.tensor(256.0, device="cuda")
                caller = torch.cuda.current_stream().cuda_stream
                streams = {}

                def record(name):
                    def hook(*args):
                        streams[name] = torch.cuda.current_stream().cuda_stream

                    return hook

                overlapped.shared_experts.register_forward_hook(record("forward"))
                overlapped.shared_experts.register_full_backward_hook(
                    record("backward")
                )
                overlapped.router.register_forward_hook(record("router"))

                results = []
                for module in (sequential, overlapped):
                    x_TD = data_TD.clone().requires_grad_()
                    # In a model the MoE input is an activation, not a leaf.
                    out_TD = module(x_TD.clone(), aux_loss_denominator=denominator)
                    out_TD.float().square().sum().backward()
                    with torch.no_grad():
                        eval_TD = module(data_TD, aux_loss_denominator=denominator)
                    grads = [x_TD.grad] + [p.grad for p in module.parameters()]
                    results.append((out_TD, eval_TD, grads))
                torch.cuda.synchronize()

                (ref_out, ref_eval, ref_grads), (out, eval_out, grads) = results
                torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
                torch.testing.assert_close(eval_out, ref_eval, rtol=0, atol=0)
                for actual, expected in zip(grads, ref_grads, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(streams["router"], caller, "router left the caller")
                self.assertNotEqual(streams["forward"], caller, "shared not on side")
                self.assertEqual(
                    streams["backward"],
                    streams["forward"],
                    "shared backward must run on its forward stream",
                )

    def test_graph_capture_replays_eager_results(self):
        """Capturing the forked forward and backward joins the side stream, and
        replays reproduce the eager output and gradients bitwise."""
        module = _build_moe(build_deepseek_v3, overlap=True)
        dim = module.shared_experts.w13.in_features
        leaf_TD = torch.randn(
            256, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        denominator = torch.tensor(256.0, device="cuda")

        def forward_backward():
            # In a model the MoE input is an activation, not a leaf.
            x_TD = leaf_TD.clone()
            out_TD = module(x_TD, aux_loss_denominator=denominator)
            grads = torch.autograd.grad(
                out_TD.float().square().sum(), (x_TD, *module.parameters())
            )
            return out_TD, *grads

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                expected = [t.detach().clone() for t in forward_backward()]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                actual = forward_backward()
        torch.cuda.current_stream().wait_stream(capture_stream)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            for a, e in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, e, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
