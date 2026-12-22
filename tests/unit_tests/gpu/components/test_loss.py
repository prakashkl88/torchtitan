# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn.functional as F
from torch._inductor.utils import run_and_get_code
from torchtitan.components.loss import cross_entropy_loss, IGNORE_INDEX
from torchtitan.distributed.local_compile import LocalCompileConfig


class TestCrossEntropyLossRegion:
    @pytest.mark.parametrize("reduction", ["sum", "none"])
    def test_backward_is_one_pointwise_kernel(self, reduction):
        """The compiled ``loss`` region's CE backward is one pointwise kernel.

        ATen's ``log_softmax`` backward sums the upstream gradient over the
        vocab, which costs an extra vocab-length loop per row in the backward
        kernel. ``"none"`` is the stacked multi-token-prediction path. Loss and
        bf16 gradient stay within 1 bf16 ulp of eager CE.
        """
        num_tokens, vocab_size = 64, 129280
        generator = torch.Generator(device="cuda").manual_seed(0)
        pred = (
            torch.randn(num_tokens, vocab_size, device="cuda", generator=generator) * 2
        ).bfloat16()
        labels = torch.randint(
            0, vocab_size, (num_tokens,), device="cuda", generator=generator
        )
        labels[::7] = IGNORE_INDEX
        weights = torch.rand(num_tokens, device="cuda", generator=generator)

        def objective(loss: torch.Tensor) -> torch.Tensor:
            return loss if reduction == "sum" else (loss * weights).sum()

        eager_pred = pred.clone().requires_grad_(True)
        eager_loss = F.cross_entropy(
            eager_pred.float(), labels, reduction=reduction, ignore_index=IGNORE_INDEX
        )
        objective(eager_loss).backward()

        LocalCompileConfig(regions=["loss"]).apply()
        try:
            compiled_pred = pred.clone().requires_grad_(True)

            def step() -> torch.Tensor:
                loss = cross_entropy_loss(compiled_pred, labels, reduction=reduction)
                objective(loss).backward()
                return loss

            compiled_loss, (forward_code, backward_code) = run_and_get_code(step)
        finally:
            LocalCompileConfig(regions=[]).apply()

        assert backward_code.count("@triton.jit") == 1, backward_code
        assert "triton_heuristics.pointwise" in backward_code, backward_code
        torch.testing.assert_close(compiled_loss, eager_loss)
        torch.testing.assert_close(
            compiled_pred.grad, eager_pred.grad, rtol=2**-7, atol=2**-20
        )
