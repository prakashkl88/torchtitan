# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from dataclasses import fields

import torch
import torch.nn as nn
from torch._inductor.utils import run_and_get_code

from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.models.common.moe import RoundRobinTokenChoiceTopKRouter
from torchtitan.models.common.moe.moe import _routing_decision, _routing_weights
from torchtitan.models.deepseek_v3.flavors import make_deepseek_v3_router_config

# T = tokens, E = experts, K = experts per token.


def _router(*, round_robin: bool, num_experts: int = 256, top_k: int = 8):
    config = make_deepseek_v3_router_config(
        dim=16,
        num_experts=num_experts,
        gate_param_init={"weight": nn.init.zeros_},
        top_k=top_k,
        route_norm=True,
        route_scale=2.5,
        num_expert_groups=8,
        num_limited_groups=4,
    )
    if round_robin:
        config = RoundRobinTokenChoiceTopKRouter.Config(
            **{
                f.name: getattr(config, f.name)
                for f in fields(RoundRobinTokenChoiceTopKRouter.Config)
            }
        )
    return config.build().cuda().train()


def _route(router, gate_TE, expert_bias_E, padding_mask_T, tokens_per_expert_E):
    """The router forward after the gate: both routing regions."""
    ids_TK = ids_KT = None
    if not router._selection_is_index_only:
        ids_TK, ids_KT = _routing_decision(
            router, gate_TE, expert_bias_E, padding_mask_T, {}
        )
        torch.testing.assert_close(ids_KT, ids_TK.t(), rtol=0, atol=0)
    return _routing_weights(
        router, gate_TE, ids_TK, ids_KT, padding_mask_T, tokens_per_expert_E, {}
    )


def _run(router, gate_TE, expert_bias_E, padding_mask_T, grad_TK, grad_scores_TE):
    gate_TE = gate_TE.detach().clone().requires_grad_()
    tokens_per_expert_E = torch.zeros(router.num_experts, device="cuda")
    weights_TK, ids_TK, routing_map_TE, scores_TE, counted_map_TE = _route(
        router, gate_TE, expert_bias_E, padding_mask_T, tokens_per_expert_E
    )
    # The counted map is the routing map without padding rows.
    torch.testing.assert_close(
        counted_map_TE, routing_map_TE & ~padding_mask_T.unsqueeze(-1)
    )
    (grad_gate_TE,) = torch.autograd.grad(
        (weights_TK, scores_TE), gate_TE, (grad_TK, grad_scores_TE)
    )
    return weights_TK, ids_TK, routing_map_TE, tokens_per_expert_E, grad_gate_TE


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestRouterLocalCompile(unittest.TestCase):
    def tearDown(self):
        LocalCompileConfig().apply()
        torch._dynamo.reset()

    def test_compiled_router_matches_eager(self):
        # Learned group-limited and forced round-robin routing, with padding.
        # Compiled selection may order each row's experts differently, so the
        # upstream gradient is defined per (token, expert) and gathered by IDs.
        for round_robin in (False, True):
            torch._dynamo.reset()
            router = _router(round_robin=round_robin)
            generator = torch.Generator(device="cuda").manual_seed(0)
            gate_TE = torch.randn(513, 256, device="cuda", generator=generator) * 2
            expert_bias_E = 0.1 * torch.randn(256, device="cuda", generator=generator)
            padding_mask_T = torch.rand(513, device="cuda", generator=generator) < 0.2
            grad_per_expert_TE = torch.randn(
                513, 256, device="cuda", generator=generator
            )
            grad_scores_TE = 1e-2 * torch.randn(
                513, 256, device="cuda", generator=generator
            )
            results = []
            for regions in ([], ["router"]):
                LocalCompileConfig(regions=regions).apply()
                _, ids_TK, _, _, _ = _run(
                    router,
                    gate_TE,
                    expert_bias_E,
                    padding_mask_T,
                    torch.zeros(513, 8, device="cuda"),
                    grad_scores_TE,
                )
                results.append(
                    _run(
                        router,
                        gate_TE,
                        expert_bias_E,
                        padding_mask_T,
                        grad_per_expert_TE.gather(-1, ids_TK),
                        grad_scores_TE,
                    )
                )
            (eager_w, eager_ids, eager_map, eager_counts, eager_grad) = results[0]
            (comp_w, comp_ids, comp_map, comp_counts, comp_grad) = results[1]
            msg = f"round_robin={round_robin}"
            torch.testing.assert_close(
                comp_ids.sort(-1).values, eager_ids.sort(-1).values, msg=msg
            )
            torch.testing.assert_close(comp_map, eager_map, msg=msg)
            torch.testing.assert_close(
                comp_counts, eager_counts, rtol=0, atol=0, msg=msg
            )
            torch.testing.assert_close(
                torch.zeros_like(gate_TE).scatter(-1, comp_ids, comp_w),
                torch.zeros_like(gate_TE).scatter(-1, eager_ids, eager_w),
                rtol=1e-5,
                atol=1e-6,
                msg=msg,
            )
            torch.testing.assert_close(
                comp_grad, eager_grad, rtol=1e-5, atol=1e-6, msg=msg
            )

    def test_compiled_router_kernel_and_graph_counts(self):
        # DeepSeek-V3 671B geometry. The decision region is one row kernel; the
        # weights region is one row kernel plus the two stages of the token-count
        # reduction forward, and one backward kernel. A split kernel costs
        # several microseconds per MoE layer.
        LocalCompileConfig(regions=["router"]).apply()
        routers = [_router(round_robin=False), _router(round_robin=False)]
        gate_TE = torch.randn(4096, 256, device="cuda", requires_grad=True)
        expert_bias_E = torch.zeros(256, device="cuda")
        tokens_per_expert_E = torch.zeros(256, device="cuda")

        def step(router):
            weights_TK, _, _, scores_TE, _ = _route(
                router, gate_TE, expert_bias_E, None, tokens_per_expert_E
            )
            return torch.autograd.grad(
                (weights_TK, scores_TE),
                gate_TE,
                (torch.ones_like(weights_TK), torch.zeros_like(scores_TE)),
            )

        _, (decision_code, weights_code, backward_code) = run_and_get_code(
            step, routers[0]
        )
        self.assertEqual(decision_code.count(".run("), 1, decision_code)
        self.assertLessEqual(weights_code.count(".run("), 3, weights_code)
        self.assertEqual(backward_code.count(".run("), 1, backward_code)
        # Both row kernels must be persistent reductions (one row in registers);
        # a looped reduction reloads the row for each of its reductions (~2-3x
        # slower). The weights kernel turns looped if it reads the IDs strided.
        for code, name in ((decision_code, "_argmax_"), (weights_code, "_sigmoid_")):
            row_kernels = [
                block
                for block in code.split("@triton_heuristics.")
                if name in block.split("def ", 1)[-1].split("(", 1)[0]
            ]
            self.assertEqual(len(row_kernels), 1, code)
            self.assertTrue(
                row_kernels[0].startswith("persistent_reduction"), row_kernels[0]
            )
        step(routers[1])
        with torch.no_grad():
            for router in routers:
                _route(router.eval(), gate_TE, expert_bias_E, None, None)
        # One graph for training and one for no-grad evaluation per region,
        # shared by layers.
        for region in (_routing_decision, _routing_weights):
            self.assertEqual(
                len(
                    torch._dynamo.eval_frame._debug_get_cache_entry_list(
                        region.__wrapped__.__code__
                    )
                ),
                2,
                region.__name__,
            )


if __name__ == "__main__":
    unittest.main()
