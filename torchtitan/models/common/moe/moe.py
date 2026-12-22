# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from typing import cast, Protocol

import spmd_types as spmd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat
from torch.optim import Optimizer

from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import (
    maybe_set_sparse_mesh,
    spmd_dense_sp_enabled,
    spmd_local_context,
    spmd_mesh_group,
    spmd_mesh_size,
    spmd_sparse_mesh,
)
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import (
    BinaryActivationFn,
    Sigmoid,
    SwiGLU,
    UnaryActivationFn,
)
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.feed_forward import DenseFeedForward, FeedForward
from torchtitan.models.common.linear import GroupedLinear, scale_rows_by_scores
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear

from .token_dispatcher import (
    EPDispatchMetadata,
    HybridEPTokenDispatcher,
    LocalTokenDispatcher,
)

# Shape suffix legend
# (https://medium.com/@NoamShazeer/shape-suffixes-good-coding-style-f836e72e24fd):
#   T = num tokens, D = model dimension,
#   F = hidden (FFN intermediate) dimension, E = num experts,
#   B = histogram bins,
#   e = num local experts (E / EP, used in token dispatcher for
#       per-local-expert token counts after EP dispatch /_permute),
#   K = top-k, N = routed tokens (T*K),
#   R = routed tokens assigned to local experts,
#   O = expert output features, I = expert input features
#       (roles, not model dims: the _grouped_mm seam takes the expert
#        weight in its stored (E, O, I) orientation, which is (E, F, D)
#        for the up/gate projections and (E, D, F) for the down one)


@local_compile(
    "moe_masked_output_postprocess", is_batch_invariant=False, is_bitwise=False
)
def _masked_output_postprocess(
    postprocess: Module, routed_output_RD: torch.Tensor, offsets_E: torch.Tensor
) -> torch.Tensor:
    """Run ``postprocess`` on non-blocking HybridEP output with capacity rows.

    HybridEP sizes the routed rows to its capacity. Rows past the last offset
    are never written: not by w2 in forward, and not by the combine backward.
    Mask them around the postprocess so its forward stays finite and its
    parameters get no gradient from them. ``torch.where`` also drops NaN
    garbage. Compiling the region fuses both masks into the postprocess kernels.
    """
    row_ids_R = torch.arange(routed_output_RD.shape[0], device=offsets_E.device)
    valid_R1 = (row_ids_R < offsets_E[-1]).unsqueeze(-1)
    routed_output_RD = postprocess(torch.where(valid_R1, routed_output_RD, 0))
    return torch.where(valid_R1, routed_output_RD, 0)


@cache
def _shared_experts_stream(device: torch.device) -> torch.Stream:
    """Return the side stream that runs overlapped shared experts on ``device``."""
    return torch.Stream(device=device)


class RoutedExperts(Module):
    """Local SPMD region with first-class grouped expert projections."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        w13: GroupedLinear.Config
        w2: GroupedLinear.Config
        token_dispatcher: LocalTokenDispatcher.Config
        activation_fn: BinaryActivationFn.Config = field(default_factory=SwiGLU.Config)
        output_postprocess: Module.Config | None = None

        def __post_init__(self) -> None:
            if self.w13.group_size != self.w2.group_size:
                raise ValueError("w13 and w2 must contain the same number of experts")
            if self.token_dispatcher.num_experts != self.w13.group_size:
                raise ValueError(
                    "token dispatcher and grouped linears must contain the same "
                    "number of experts"
                )
            if self.w13.in_features != self.w2.out_features:
                raise ValueError("w13 input and w2 output dimensions must match")
            if self.w13.num_linears != 2:
                raise ValueError("w13 output must contain gate and up projections")
            if self.w13.out_features != self.w2.in_features:
                raise ValueError("w13 output and w2 input dimensions must match")
            if self.w2.num_linears != 1:
                raise ValueError("w2 must contain one down projection")

    def __init__(self, config: Config):
        super().__init__()
        self.w13 = config.w13.build()
        self.w2 = config.w2.build()
        self.activation_fn = config.activation_fn.build()
        self.output_postprocess = (
            config.output_postprocess.build()
            if config.output_postprocess is not None
            else None
        )
        self.token_dispatcher = config.token_dispatcher.build()

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        del buffer_device
        self.token_dispatcher.init_buffer()

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch tokens to experts, compute, and combine each token's routes.

        When parallelized, ``local_spmd`` (from ``sharding_config``) establishes
        the local SPMD types for the forward body.

        ``padding_mask_T`` is unused: padding rows are dispatched and computed
        like real tokens, and the router already leaves them out of the
        load-balancing statistics.
        """
        # TODO(acisseJZhong): skip padding rows' dispatch, expert compute and
        # combine in the stock token dispatchers too, as Dist-MoE does.
        del padding_mask_T
        (
            routed_input_RD,
            num_global_tokens_per_local_expert_e,
            metadata,
        ) = self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
        )
        offsets_E = torch.cumsum(
            num_global_tokens_per_local_expert_e,
            dim=0,
            dtype=torch.int32,
        )

        with maybe_set_sparse_mesh():
            # w13 and w2 declare their own remat regions (<fqn>.grouped_mm).
            # The bf16 cast reads the dispatched tokens with bare ops.
            remat.recompute_needs_tensor(routed_input_RD)
            gate_up_R2F = self.w13(routed_input_RD.bfloat16(), offsets_E)
            remat.recompute_needs_tensor(gate_up_R2F)
            hidden_RF = self.activation_fn(gate_up_R2F, offsets=offsets_E)
            if (
                isinstance(metadata, EPDispatchMetadata)
                and self.output_postprocess is None
            ):
                routed_output_RD = self.w2(
                    hidden_RF, offsets_E, scores_R=metadata.scores_R
                )
            else:
                routed_output_RD = self.w2(hidden_RF, offsets_E)
            # A real dtype cast and the output postprocess read the w2 output with
            # bare ops, so pin it only then. In the common bf16 case without a
            # postprocess, type_as is a no-op and the w2 output goes straight to
            # the combine region, so an unconditional pin would keep it alive
            # even when w2 and the combine are both saved.
            if (
                routed_output_RD.dtype != routed_input_RD.dtype
                or self.output_postprocess is not None
            ):
                remat.recompute_needs_tensor(routed_output_RD)
            routed_output_RD = routed_output_RD.type_as(routed_input_RD)
            if self.output_postprocess is not None:
                # Non-blocking HybridEP leaves rows past offsets_E[-1] unwritten.
                # DeepEP needs no mask: training uses its compact layout, which
                # has no such rows, and its expand layout runs only without grad.
                if (
                    isinstance(self.token_dispatcher, HybridEPTokenDispatcher)
                    and self.token_dispatcher.non_blocking_capacity_factor is not None
                ):
                    routed_output_RD = _masked_output_postprocess(
                        self.output_postprocess, routed_output_RD, offsets_E
                    )
                else:
                    routed_output_RD = self.output_postprocess(routed_output_RD)
                if isinstance(metadata, EPDispatchMetadata):
                    # A nonlinear postprocess must run before score multiplication.
                    remat.recompute_needs_tensor(routed_output_RD, metadata.scores_R)
                    routed_output_RD = scale_rows_by_scores(
                        routed_output_RD, metadata.scores_R
                    )
        out_TD = self.token_dispatcher.combine(
            routed_output_RD,
            metadata,
            x_TD,
        )
        return out_TD


def _topk_columns(values_TE: torch.Tensor, top_k: int) -> list[torch.Tensor]:
    """Return the indices of each row's ``top_k`` largest values as ``[T, 1]`` columns.

    Each round takes the row argmax, which picks the lowest index among ties, and
    then masks it with ``-inf``. Inductor fuses the rounds into the row kernel
    that computes ``values_TE`` and into the consumers of each column. It
    can't fuse reads of per-k slices of one ``[T, K]`` tensor, such as the
    output of ``torch.topk``, back into that kernel. Every row must hold at least
    ``top_k`` values above ``-inf``.

    Args:
        values_TE: Values to rank ``(T, E)``.
        top_k: Number of indices per row.

    Returns:
        ``top_k`` int64 index tensors ``(T, 1)``, largest value first.
    """
    expert_E = torch.arange(values_TE.shape[-1], device=values_TE.device)
    ids_T1 = []
    for k in range(top_k):
        id_T1 = values_TE.argmax(dim=-1, keepdim=True)
        ids_T1.append(id_T1)
        if k + 1 < top_k:
            values_TE = torch.where(expert_E == id_T1, float("-inf"), values_TE)
    return ids_T1


@spmd.register_local_autograd_function
class _SelectedScores(torch.autograd.Function):
    """Gather, normalize and scale the selected scores, with a dense backward.

    The forward reads each selected score with a masked row sum instead of a
    gather, so Inductor keeps it in the routing row kernel. The backward writes
    the score gradient as one ``[T, E]`` select chain instead of a scatter into
    zeros, so Inductor fuses it with the score function's backward.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        scores_TE: torch.Tensor,
        saved_ids: torch.Tensor,
        saved_ids_are_rows: bool,
        route_norm: bool,
        route_norm_epsilon: float,
        route_scale: float,
        *ids_T1: torch.Tensor,
    ) -> torch.Tensor:
        """Weight the experts in ``ids_T1`` (``K`` columns ``(T, 1)``).

        ``saved_ids`` holds the same IDs for backward, as ``(K, T)`` when
        ``saved_ids_are_rows`` else ``(T, K)``: the caller saves whichever
        buffer it already materializes.
        """
        expert_E = torch.arange(scores_TE.shape[-1], device=scores_TE.device)
        selected_T1 = [
            torch.where(expert_E == id_T1, scores_TE, 0.0).sum(dim=-1, keepdim=True)
            for id_T1 in ids_T1
        ]
        denominator_T1 = torch.ones_like(selected_T1[0])
        if route_norm:
            denominator_T1 = selected_T1[0]
            for score_T1 in selected_T1[1:]:
                denominator_T1 = denominator_T1 + score_T1
            denominator_T1 = denominator_T1 + route_norm_epsilon
        ctx.route_norm = route_norm
        ctx.route_scale = route_scale
        ctx.num_experts = scores_TE.shape[-1]
        ctx.saved_ids_are_rows = saved_ids_are_rows
        ctx.save_for_backward(denominator_T1, saved_ids, *selected_T1)
        return torch.cat(
            [score_T1 / denominator_T1 * route_scale for score_T1 in selected_T1],
            dim=-1,
        )

    @staticmethod
    def backward(  # pyrefly: ignore[bad-override]
        ctx, grad_TK: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        denominator_T1, saved_ids, *selected_T1 = ctx.saved_tensors
        top_k = len(selected_T1)
        ids_T1 = (
            [id_T.unsqueeze(-1) for id_T in saved_ids]
            if ctx.saved_ids_are_rows
            else saved_ids.split(1, dim=-1)
        )
        scaled_T1 = [grad_TK[:, k : k + 1] * ctx.route_scale for k in range(top_k)]
        # d(s_k / D) / ds_j = [j == k] / D - s_k / D^2: every selected score also
        # receives the normalizer term.
        normalizer_T1 = torch.zeros_like(denominator_T1)
        if ctx.route_norm:
            for grad_T1, score_T1 in zip(scaled_T1, selected_T1):
                normalizer_T1 = normalizer_T1 - grad_T1 * (
                    score_T1 / denominator_T1 / denominator_T1
                )
        expert_E = torch.arange(ctx.num_experts, device=grad_TK.device)
        grad_scores_TE = torch.zeros(
            grad_TK.shape[0],
            ctx.num_experts,
            device=grad_TK.device,
            dtype=grad_TK.dtype,
        )
        for id_T1, grad_T1 in zip(ids_T1, scaled_T1):
            grad_scores_TE = torch.where(
                expert_E == id_T1,
                grad_T1 / denominator_T1 + normalizer_T1,
                grad_scores_TE,
            )
        return (grad_scores_TE, None, None, None, None, None, *(None,) * top_k)


# Inductor options for both router regions. The realize thresholds keep long
# pointwise chains (the group ranking, the backward's per-row coefficients) inline
# in their consumers; with the defaults Inductor realizes them and splits the
# kernels. prefer_nd_tiling tiles the backward as rows x E, so the per-row
# coefficients are computed once per row instead of per element. The extra
# autotune config (one row, one warp) is the fastest tile for that backward and is
# missing from Inductor's default 2D pointwise candidates. The kernels take a few
# microseconds, so autotuning times 16 unrolled CUDA graph replays: eager timing
# mostly measures launch overhead and picks configs at random across processes
# (the round-robin row kernel took 4.7 or 8.0 us; with one replay the backward
# still flipped between the extra tile and 32x32).
_ROUTER_COMPILE_OPTIONS = {
    "autotune_cudagraph_benchmarking": True,
    "autotune_cudagraph_benchmarking_iters": 16,
    "triton.prefer_nd_tiling": True,
    "triton.extra_kernel_configs": {
        "version": 1,
        "rules": [
            {
                "kind": "POINTWISE",
                "ndim": 2,
                "configs": [{"block": {"x": 256, "y": 1}, "num_warps": 1}],
            }
        ],
    },
    "realize_reads_threshold": 64,
    "realize_acc_reads_threshold": 64,
    "realize_opcount_threshold": 1024,
}


@local_compile(
    "router",
    is_batch_invariant=False,
    is_bitwise=False,
    options=_ROUTER_COMPILE_OPTIONS,
)
def _routing_decision(
    router: TokenChoiceTopKRouter,
    gate_TE: torch.Tensor,
    expert_bias_E: torch.Tensor | None,
    padding_mask_T: torch.Tensor | None,
    router_kwargs: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select experts from the gate output (score-dependent selection only).

    The caller retains this region under activation checkpointing, so replay
    reuses the selection; its IDs are the only routing tensors kept. It saves
    nothing for backward: selection has no gradient. Compiled, it is one row
    kernel.

    Args:
        router: The router whose configuration and selection to use.
        gate_TE: Gate projection output ``(T, E)``.
        expert_bias_E: Optional load-balancing bias ``(E,)``.
        padding_mask_T: Optional boolean ``(T,)`` mask, true for padding.
        router_kwargs: Extra selection arguments, such as DeepSeek V4's token IDs.

    Returns:
        Expert IDs ``(T, K)``, and the same IDs as ``(K, T)`` for
        ``_routing_weights``. Eager, the second is a transposed view. Compiled,
        it is a second buffer written by the row kernel: the weights region's
        row reduction must read each choice contiguously, since strided ``(T, K)``
        loads make Inductor generate a looped reduction there (~3 us slower).
    """
    scores_TE = router.score_func(gate_TE.detach())
    if not torch.compiler.is_compiling():
        topk_expert_ids_TK = router._select_experts(
            scores_TE, expert_bias_E, padding_mask_T=padding_mask_T, **router_kwargs
        )
        return topk_expert_ids_TK, topk_expert_ids_TK.t()
    ids_T1 = router._select_expert_columns(
        scores_TE, expert_bias_E, padding_mask_T=padding_mask_T, **router_kwargs
    )
    return torch.cat(ids_T1, dim=-1), torch.cat([id_T1.view(1, -1) for id_T1 in ids_T1])


@local_compile(
    "router",
    is_batch_invariant=False,
    is_bitwise=False,
    options=_ROUTER_COMPILE_OPTIONS,
)
def _routing_weights(
    router: TokenChoiceTopKRouter,
    gate_TE: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor | None,
    topk_expert_ids_KT: torch.Tensor | None,
    padding_mask_T: torch.Tensor | None,
    tokens_per_expert_E: torch.Tensor | None,
    router_kwargs: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score and weight the selected experts, build the routing maps, count tokens.

    Bare from ``torch_remat``'s view: checkpoint replay recomputes it from the
    gate output and the retained IDs, and the caller passes no count buffer then.
    Index-only selection (``router._selection_is_index_only``) has nothing to
    retain, so it runs here instead of in ``_routing_decision``. Compiled, it is
    one forward row kernel plus the token-count column reduction, and one
    backward kernel.

    Args:
        router: The router whose selection, score function and normalization to use.
        gate_TE: Gate projection output ``(T, E)``.
        topk_expert_ids_TK: Expert IDs ``(T, K)`` from ``_routing_decision``, or
            None for index-only selection.
        topk_expert_ids_KT: The same IDs as ``(K, T)``, or None for index-only
            selection.
        padding_mask_T: Optional boolean ``(T,)`` mask, true for padding.
        tokens_per_expert_E: Buffer that accumulates this call's non-padding
            token counts per expert, or None to skip counting.
        router_kwargs: Extra selection arguments for index-only selection.

    Returns:
        Routing weights ``(T, K)``, expert IDs ``(T, K)``, routing map ``(T, E)``,
        scores ``(T, E)`` and the routing map without padding rows ``(T, E)``,
        which the token count and the load-balancing statistics share.
    """
    scores_TE = router.score_func(gate_TE)
    if torch.compiler.is_compiling():
        if topk_expert_ids_KT is None:
            # The position-only columns stay index expressions in the row kernel,
            # which also writes the (T, K) IDs for dispatch and backward.
            ids_T1 = router._select_expert_columns(
                scores_TE.detach(), None, padding_mask_T=padding_mask_T, **router_kwargs
            )
            topk_expert_ids_TK = torch.cat(ids_T1, dim=-1)
            saved_ids, saved_ids_are_rows = topk_expert_ids_TK, False
        else:
            assert topk_expert_ids_TK is not None, "both ID layouts or neither"
            ids_T1 = [id_T.unsqueeze(-1) for id_T in topk_expert_ids_KT]
            saved_ids, saved_ids_are_rows = topk_expert_ids_KT, True
        topk_scores_TK = _SelectedScores.apply(
            scores_TE,
            saved_ids,
            saved_ids_are_rows,
            router.route_norm,
            router.route_norm_epsilon,
            router.route_scale,
            *ids_T1,
        )
        # A comparison chain rather than a scatter, so it stays in the row kernel.
        expert_E = torch.arange(router.num_experts, device=scores_TE.device)
        routing_map_TE = expert_E == ids_T1[0]
        for id_T1 in ids_T1[1:]:
            routing_map_TE = routing_map_TE | (expert_E == id_T1)
    else:
        if topk_expert_ids_TK is None:
            topk_expert_ids_TK = router._select_experts(
                scores_TE.detach(), None, padding_mask_T=padding_mask_T, **router_kwargs
            )
        # The expert bias is only used for routing. The gating value is
        # still derived from the original scores.
        topk_scores_TK = scores_TE.gather(dim=-1, index=topk_expert_ids_TK)
        if router.route_norm:
            denominator_T1 = (
                topk_scores_TK.sum(dim=-1, keepdim=True) + router.route_norm_epsilon
            )
            topk_scores_TK = topk_scores_TK / denominator_T1
        topk_scores_TK = topk_scores_TK * router.route_scale
        # Under TP/SP the router outputs are sharded on the token dimension;
        # scatter_ writes along the replicated expert dimension and therefore
        # needs no redistribution.
        routing_map_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
            -1, topk_expert_ids_TK, True
        )
    counted_map_TE = (
        routing_map_TE
        if padding_mask_T is None
        else routing_map_TE & ~padding_mask_T.unsqueeze(-1)
    )
    if tokens_per_expert_E is not None:
        with torch.no_grad():
            tokens_per_expert_E.add_(counted_map_TE.sum(dim=0))
    return (
        topk_scores_TK,
        topk_expert_ids_TK,
        routing_map_TE,
        scores_TE,
        counted_map_TE,
    )


class TokenChoiceTopKRouter(Module):
    """This class implements token-choice routing. In token-choice top-K routing, each token is
    routed to top K experts based on the router scores.
    """

    _selection_is_index_only: bool = False
    """Whether selection depends only on token positions, not on scores. Such
    selection is recomputed with the routing weights instead of retained, so it
    must be deterministic and free of side effects."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int
        gate: HiMidLoLinear.Config
        score_func: UnaryActivationFn.Config
        top_k: int = 1
        route_norm: bool = False
        route_norm_epsilon: float = 1e-20
        route_scale: float = 1.0
        aux_loss: AuxLoss.Config | None = None
        freeze_gate: bool = False
        """Keep ``gate.weight`` (and ``gate.bias``, if any) at their loaded values: no gradient,
        no optimizer state. The gate's input still gets gradients."""

    def __init__(self, config: Config):
        super().__init__()
        self.gate = config.gate.build()
        if config.freeze_gate:
            self.gate.requires_grad_(False)
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.score_func = config.score_func.build()
        self.route_norm = config.route_norm
        self.route_norm_epsilon = config.route_norm_epsilon
        self.route_scale = config.route_scale
        self.aux_loss = config.aux_loss.build() if config.aux_loss is not None else None
        # tokens_per_expert_E will be used to track expert usage and to update the expert bias for load balancing
        self.register_buffer(
            "tokens_per_expert_E",
            torch.zeros(config.num_experts, dtype=torch.float32),
            persistent=False,
        )

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # After ``to_empty()``, the existing buffer records the target device.
            buffer_device = self.tokens_per_expert_E.device
        self.tokens_per_expert_E = torch.zeros(
            self.num_experts,
            dtype=torch.float32,
            device=buffer_device,
        )

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        scores_for_choice_TE = (
            scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
        )
        return torch.topk(
            scores_for_choice_TE, k=self.top_k, dim=-1, sorted=False
        ).indices

    def _select_expert_columns(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> list[torch.Tensor]:
        """Select experts as ``top_k`` ``[T, 1]`` columns in the compiled router region.

        Runs ``_select_experts``, so every subclass selects correctly. Subclasses
        whose selection Inductor can fuse into the routing row kernel override it
        with a row-local form built on ``_topk_columns``.
        """
        return list(
            self._select_experts(scores_TE, expert_bias_E, **router_kwargs).split(
                1, dim=-1
            )
        )

    def forward(
        self,
        x_TD: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x_TD: Input ``(T, D)``.
            expert_bias_E: Optional load-balancing bias ``(E,)``.
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.

        Returns:
            topk_scores_TK: Routing scores ``(T, K)``.
            topk_expert_ids_TK: Expert indices ``(T, K)``.
            routing_map_TE: One-hot boolean routing map ``(T, E)``.
        """
        # HiMidLoLinear returns FP32, so configured scoring runs in FP32.
        gate_TE = self.gate(x_TD)
        # Both routing regions read the router gate projection output.
        remat.recompute_needs_tensor(gate_TE)

        if padding_mask_T is not None:
            if padding_mask_T.dtype != torch.bool:
                raise ValueError(
                    "padding_mask_T must have dtype bool, "
                    f"got {padding_mask_T.dtype}."
                )
            if padding_mask_T.shape != gate_TE.shape[:-1]:
                raise ValueError(
                    "padding_mask_T must have shape matching the routing-map "
                    f"token axis, got {tuple(padding_mask_T.shape)} for gate "
                    f"output {tuple(gate_TE.shape)}."
                )

        # Only a score-dependent routing decision is retained: checkpoint replay
        # reuses the selected IDs, and recomputes the scores, weights and maps
        # from the gate output (index-only selection too). The token count skips
        # replay.
        topk_expert_ids_TK = topk_expert_ids_KT = None
        if not self._selection_is_index_only:
            topk_expert_ids_TK, topk_expert_ids_KT = remat.region(
                _routing_decision,
                "routing_decision",
                recompute=False,
            )(self, gate_TE, expert_bias_E, padding_mask_T, router_kwargs)
            remat.recompute_needs_tensor(topk_expert_ids_TK, topk_expert_ids_KT)
        (
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
            scores_TE,
            counted_map_TE,
        ) = _routing_weights(
            self,
            gate_TE,
            topk_expert_ids_TK,
            topk_expert_ids_KT,
            padding_mask_T,
            (
                self.tokens_per_expert_E
                if self.training and not remat.is_recomputing()
                else None
            ),
            router_kwargs,
        )
        # The auxiliary-loss gradient is injected into topk_scores_TK on
        # backward; see ``AuxLoss.inject``.
        if self.training and self.aux_loss is not None:
            if aux_loss_denominator is None:
                raise ValueError("An auxiliary-loss denominator is required.")
            topk_scores_TK = self.aux_loss(
                scores_TE,
                counted_map_TE,
                carrier=topk_scores_TK,
                padding_mask_T=padding_mask_T,
                denominator=aux_loss_denominator,
            )
        return (
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
        )


class RoundRobinTokenChoiceTopKRouter(TokenChoiceTopKRouter):
    """Route token-expert assignments round-robin with exact balance."""

    _selection_is_index_only = True

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        pass

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        del expert_bias_E, router_kwargs
        num_tokens = scores_TE.shape[0]
        return (
            torch.arange(
                num_tokens * self.top_k,
                device=scores_TE.device,
                dtype=torch.int64,
            ).reshape(num_tokens, self.top_k)
            % self.num_experts
        )

    def _select_expert_columns(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> list[torch.Tensor]:
        del expert_bias_E, router_kwargs
        token_T1 = torch.arange(scores_TE.shape[0], device=scores_TE.device).unsqueeze(
            -1
        )
        return [
            (token_T1 * self.top_k + k) % self.num_experts for k in range(self.top_k)
        ]


class QuantileBalancedTopKRouter(TokenChoiceTopKRouter):
    """Top-k router that uses a biased Top-(k+1) cutoff during training."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        num_bins: int

    def __init__(self, config: Config):
        super().__init__(config)
        if not isinstance(self.score_func, Sigmoid):
            raise ValueError("Quantile balancing requires sigmoid router scores.")
        self.quantile_balancer = QuantileBalancer.Config(
            num_experts=self.num_experts,
            top_k=self.top_k,
            num_bins=config.num_bins,
        ).build()

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        padding_mask_T: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        if expert_bias_E is None:
            raise ValueError("Quantile balancing requires an expert bias.")
        biased_scores_TE = scores_TE + expert_bias_E
        topk_plus_one_scores, topk_plus_one_expert_ids = torch.topk(
            biased_scores_TE,
            k=self.top_k + 1,
            dim=-1,
            sorted=True,
        )
        if self.training and not remat.is_recomputing():
            self.quantile_balancer.observe(
                scores_TE,
                topk_plus_one_scores[:, self.top_k :],
                expert_bias_E,
                padding_mask_T,
            )
        return topk_plus_one_expert_ids[:, : self.top_k].contiguous()


class QuantileBalancer(Module):
    """Accumulate and recover histogram-based quantile bias updates.

    For scores bounded between zero and one, required expert biases lie between
    the current minimum bias minus one and maximum bias plus one. Each training
    micro-batch is accumulated into uniform bins over that interval.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int
        top_k: int
        num_bins: int

    def __init__(self, config: Config):
        super().__init__()
        if not 0 < config.top_k < config.num_experts:
            raise ValueError("top_k must be between zero and num_experts.")
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.num_bins = config.num_bins
        self.register_buffer(
            "required_bias_histogram_EB",
            torch.zeros(config.num_experts, config.num_bins, dtype=torch.int32),
            persistent=False,
        )

    def observe(
        self,
        scores_TE: torch.Tensor,
        cutoff_T1: torch.Tensor,
        expert_bias_E: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
    ) -> None:
        """Accumulate required-bias histograms for one local micro-batch."""
        if not self.training:
            return

        with spmd.no_typecheck(), torch.no_grad():
            lower_bound = expert_bias_E.min() - 1.0
            bin_width = (
                expert_bias_E.max() - expert_bias_E.min() + 2.0
            ) / self.num_bins
            required_bias_TE = cutoff_T1 - scores_TE
            bin_indices_TE = torch.floor(
                (required_bias_TE - lower_bound) / bin_width
            ).to(torch.int64)
            bin_indices_ET = bin_indices_TE.clamp_(0, self.num_bins - 1).transpose(0, 1)
            histogram_updates_ET = torch.ones_like(
                bin_indices_ET,
                dtype=self.required_bias_histogram_EB.dtype,
            )
            if padding_mask_T is not None:
                histogram_updates_ET = histogram_updates_ET * (
                    ~padding_mask_T
                ).unsqueeze(0)
            self.required_bias_histogram_EB.scatter_add_(
                1,
                bin_indices_ET,
                histogram_updates_ET,
            )

    def estimate_expert_bias(
        self,
        histogram_EB: torch.Tensor,
        expert_bias_E: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate the next mean-centered expert bias from the histogram."""
        counts_E = histogram_EB.sum(dim=-1, dtype=torch.int64)
        target_count_E = counts_E.float() * (self.top_k / self.num_experts)
        cumulative_counts_EB = histogram_EB.cumsum(dim=-1, dtype=torch.int64)
        target_rank_E = target_count_E.ceil().to(torch.int64)
        target_bin_E = (cumulative_counts_EB < target_rank_E.unsqueeze(-1)).sum(dim=-1)

        target_bin_E1 = target_bin_E.unsqueeze(-1)
        counts_in_bin_E = histogram_EB.gather(-1, target_bin_E1).squeeze(-1)
        counts_before_E = (
            cumulative_counts_EB.gather(-1, target_bin_E1).squeeze(-1) - counts_in_bin_E
        )
        fraction_E = (
            target_count_E - counts_before_E.float()
        ) / counts_in_bin_E.float()

        bin_width = (expert_bias_E.max() - expert_bias_E.min() + 2.0) / self.num_bins
        quantile_position_E = target_bin_E.float() + fraction_E
        return (quantile_position_E - quantile_position_E.mean()) * bin_width

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.required_bias_histogram_EB.device
        with torch.device(buffer_device):
            self.required_bias_histogram_EB = torch.zeros(
                self.num_experts,
                self.num_bins,
                dtype=torch.int32,
            )


def _balance_stats_and_denominator(
    scores_TE: torch.Tensor,
    routing_map_TE: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    top_k: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-token ``[counted expert, normalized score]`` rows and denominators.

    Args:
        scores_TE: Router scores ``(T, E)``.
        routing_map_TE: Router dispatch map ``(T, E)``; counted when ``top_k``
            is None.
        padding_mask_T: Boolean ``(T,)`` mask that is true for padding.
        top_k: None counts ``routing_map_TE`` and normalizes like
            ``F.normalize(p=1)``. An int counts each token's ``top_k`` largest
            normalized scores (ties go to the lower expert index) and
            normalizes by ``sum + 1e-20``.

    Returns:
        ``(stats_T2E, denominator_T1)``: ``stats_T2E[:, 0]`` is the counted
        expert indicator and ``stats_T2E[:, 1]`` the normalized score, both zero
        on padding rows, so one column reduction yields counts and score sums.
        Padding rows have an infinite denominator, which zeroes their
        normalized scores and their gradient.
    """
    if top_k is None:
        denominator_T1 = scores_TE.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        denominator_T1 = scores_TE.sum(dim=-1, keepdim=True) + 1e-20
    if padding_mask_T is not None:
        denominator_T1 = denominator_T1.masked_fill(
            padding_mask_T.unsqueeze(-1), float("inf")
        )
    probs_TE = scores_TE / denominator_T1
    if top_k is None:
        selected_TE = routing_map_TE
    elif torch.compiler.is_compiling():
        # Top-k membership as k rounds of (row max, lowest index attaining it):
        # two plain row reductions per round that fuse into the row kernel,
        # unlike a topk + scatter pair (but ~100 kernels in eager). This needs
        # only a membership mask, so it uses int32 index math instead of the
        # router's int64 _topk_columns ids, which measured slower here.
        E = scores_TE.size(-1)
        expert_ids_E = torch.arange(E, device=scores_TE.device, dtype=torch.int32)
        remaining_TE = probs_TE
        selected_TE = torch.zeros_like(scores_TE, dtype=torch.bool)
        for _ in range(top_k):
            max_T1 = remaining_TE.amax(dim=-1, keepdim=True)
            chosen_T1 = torch.where(remaining_TE == max_T1, expert_ids_E, E).amin(
                dim=-1, keepdim=True
            )
            chosen_TE = expert_ids_E == chosen_T1
            selected_TE = selected_TE | chosen_TE
            remaining_TE = remaining_TE.masked_fill(chosen_TE, float("-inf"))
    else:
        # Same selection: a stable descending sort ranks ties by lower index.
        expert_ids_TK = probs_TE.sort(dim=-1, descending=True, stable=True).indices[
            :, :top_k
        ]
        selected_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(
            -1, expert_ids_TK, True
        )
    if top_k is not None and padding_mask_T is not None:
        # The router already masks its dispatch map.
        selected_TE = selected_TE & ~padding_mask_T.unsqueeze(-1)
    stats_T2E = torch.stack((selected_TE.to(scores_TE.dtype), probs_TE), dim=1)
    return stats_T2E, denominator_T1


@local_compile("moe_aux_loss", is_batch_invariant=False, is_bitwise=False)
def _microbatch_load_balance_local_stats(
    scores_TE: torch.Tensor,
    routing_map_TE: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    top_k: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute this rank's per-expert counts and normalized-score sums."""
    stats_T2E, _ = _balance_stats_and_denominator(
        scores_TE, routing_map_TE, padding_mask_T, top_k
    )
    counts_E, prob_sums_E = stats_T2E.sum(dim=0)
    return counts_E, prob_sums_E


# The fused forward sums columns as static row-block partials and combines them
# unrolled in the kernel that also normalizes frequencies and takes the dot;
# Inductor's own split reduction would add a separate combine kernel. The
# partial count gives the column reduction enough row blocks (CTAs) at E = 256.
_FUSED_BALANCE_LOSS_PARTIALS = 32
# The kernels take microseconds:
# - Programmatic dependent launch overlaps each kernel's launch with its
#   predecessor's tail (kernels wait on the predecessor before their loads).
# - Eager autotuning samples mostly measure host launch and argument cloning, so
#   time CUDA graph replays instead. The forward's scores were just written by
#   the router (warm L2, so unrolled replays); the backward reads them from HBM
#   long after (one flushed replay per sample).
_FUSED_BALANCE_LOSS_FORWARD_OPTIONS = {
    "split_reductions": False,
    "triton.enable_pdl": True,
    "autotune_cudagraph_benchmarking": True,
    "autotune_cudagraph_benchmarking_iters": 16,
}
_FUSED_BALANCE_LOSS_BACKWARD_OPTIONS = {
    "triton.enable_pdl": True,
    "autotune_cudagraph_benchmarking": True,
}


@local_compile(
    "moe_aux_loss",
    is_batch_invariant=False,
    is_bitwise=False,
    options=_FUSED_BALANCE_LOSS_FORWARD_OPTIONS,
)
def _microbatch_load_balance_loss_forward(
    scores_TE: torch.Tensor,
    routing_map_TE: torch.Tensor,
    padding_mask_T: torch.Tensor | None,
    top_k: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the raw loss, frequencies ``f_E`` and the score denominators."""
    T, E = scores_TE.shape
    stats_T2E, denominator_T1 = _balance_stats_and_denominator(
        scores_TE, routing_map_TE, padding_mask_T, top_k
    )
    # 1. One column reduction over [T, 2, E] stats yields counts and score sums
    #    per row block. In top-k mode the row kernel writes the stats once,
    #    keeping the selection rounds out of the column reduction's loop.
    # 2. The partials are combined by unrolled adds, so the combine, Eq. 18's
    #    normalization and Eq. 17's dot run as one persistent kernel (eager
    #    would launch one kernel per add, so it sums all rows at once).
    num_partials = (
        math.gcd(T, _FUSED_BALANCE_LOSS_PARTIALS)
        if torch.compiler.is_compiling()
        else 1
    )
    partials_P2E = stats_T2E.view(num_partials, T // num_partials, 2, E).sum(dim=1)
    counts_E, prob_sums_E = partials_P2E[0]
    for partial in range(1, num_partials):
        counts_E = counts_E + partials_P2E[partial, 0]
        prob_sums_E = prob_sums_E + partials_P2E[partial, 1]
    f_E = F.normalize(counts_E, p=1, dim=0) * E
    return (f_E * prob_sums_E).sum(), f_E, denominator_T1


@local_compile(
    "moe_aux_loss",
    is_batch_invariant=False,
    is_bitwise=False,
    options=_FUSED_BALANCE_LOSS_BACKWARD_OPTIONS,
)
def _microbatch_load_balance_loss_backward(
    grad_loss: torch.Tensor,
    scores_TE: torch.Tensor,
    f_E: torch.Tensor,
    denominator_T1: torch.Tensor,
    top_k: int | None,
) -> torch.Tensor:
    """Return the scores' gradient of ``sum_i f_i * sum_t s_ti / d_t``.

    Padding rows need no mask: their infinite ``d_t`` zeroes every term.
    """
    coefficients_E = grad_loss * f_E
    # d(s / d)/ds through d: -sum_i c_i s_ti / d_t^2, times dd/ds.
    denominator_grad_T1 = (
        -coefficients_E * (scores_TE / denominator_T1 / denominator_T1)
    ).sum(dim=-1, keepdim=True)
    grad_TE = coefficients_E / denominator_T1
    if top_k is None:
        # F.normalize: dd/ds = sign(s) above the 1e-12 clamp, zero at or below.
        grad_TE = (
            grad_TE
            + torch.where(denominator_T1 > 1e-12, denominator_grad_T1, 0.0)
            * scores_TE.sign()
        )
    else:
        grad_TE = grad_TE + denominator_grad_T1
    return grad_TE


class _MicrobatchLoadBalanceLoss(torch.autograd.Function):
    """Microbatch-wise balance loss with compiled forward and backward regions.

    The forward region saves only the ``[E]`` frequencies and ``[T, 1]``
    denominators besides the scores; normalized scores, the selection and the
    column partials stay temporaries. Inputs are detached before the forward
    region so a ``no_grad`` call reuses its graph.
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
        top_k: int | None,
    ) -> torch.Tensor:
        loss, f_E, denominator_T1 = _microbatch_load_balance_loss_forward(
            scores_TE.detach(), routing_map_TE, padding_mask_T, top_k
        )
        ctx.top_k = top_k
        ctx.save_for_backward(scores_TE, f_E, denominator_T1)
        return loss

    @staticmethod
    def spmd_typecheck(result, *, scores_TE, routing_map_TE, padding_mask_T, top_k):
        # Every reduction needs complete token and expert dims; callers use
        # this path only when no mesh axis shards the token stream.
        if padding_mask_T is not None:
            spmd.rules.ignore(padding_mask_T)
        spmd.rules.einsum("__,__->", scores_TE, routing_map_TE, out=result)

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):  # pyrefly: ignore[bad-override]
        scores_TE, f_E, denominator_T1 = ctx.saved_tensors
        grad_scores_TE = _microbatch_load_balance_loss_backward(
            grad_loss, scores_TE, f_E, denominator_T1, ctx.top_k
        )
        return grad_scores_TE, None, None, None


class MicrobatchWiseLoadBalanceLoss(AuxLoss):
    """Per-forward MoE load-balance gradient (DeepSeek-V3 Sec 2.1.2 Eqs 17-20).

    The balancing unit is one forward's folded token stream (a DP-local
    microbatch).  Global (corpus-level) balance is left to the
    auxiliary-loss-free bias path (``expert_bias_E``); this loss only
    discourages extreme load imbalance within individual forwards (samples),
    per the DeepSeek-V3 design (Sec 2.1.2, "Complementary Sequence-Wise
    Auxiliary Loss").

    With ``E`` experts, top-``K`` selection and ``T`` valid tokens per forward:

    Eq. 18: ``f_i = (E / (K T)) * sum_t 1[token t routes to expert i]``
    Eq. 19: ``p_i = (1 / T) * sum_t s'_t,i``,
            where ``s'_t,i = s_t,i / sum_j s_t,j`` is the per-token
            normalized score.
    Eq. 17: ``L_bal = sum_i f_i * p_i``

    The returned value is ``T * L_bal`` (token-mode): Eqs 17-20 define a
    per-token-normalized value, while ``AuxLoss`` scales every auxiliary
    loss by the reciprocal of the step's global routing-token count, so the
    sum-type form keeps the injected weight at ``coeff * L_bal``.

    The counts (Eq. 18) and normalized-score sums (Eq. 19) are sums over the
    folded token dim, hence Partial over the mesh axes that shard it (CP
    always, plus TP under EP).  They are all-reduced to Invariant before
    the formula, so every rank computes the same per-forward loss.  The
    one-hot counts are non-differentiable: the gradient reaches the router
    only through the normalized-score sums and the top-k score carrier.
    ``T`` is the forward's token count: the code evaluates Eq. 18 in the
    T-free form ``f_i = E * counts_i / sum_j counts_j``, which equals
    ``(E / (K T)) * counts_i`` because each token contributes K entries, so
    ``sum_j counts_j = K T``.  That needs no shape or mesh-degree assumption
    and follows any masking the router applies to the routing map.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        top_k: int | None = None
        """None counts the router's dispatch map. A positive value counts each
        valid token's ``top_k`` largest normalized scores instead (Eq. 18 with
        unbiased affinities: no expert bias, no group limit, independent of
        forced or balanced dispatch), with scores normalized by
        ``sum + 1e-20`` as in NVIDIA's MLPerf DeepSeek-V3 reference."""

        def __post_init__(self):
            if self.top_k is not None and self.top_k <= 0:
                raise ValueError(f"top_k must be positive, got {self.top_k}")

    def __init__(self, config: Config):
        super().__init__(config)
        self.top_k = config.top_k

    def forward(
        self,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        carrier: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the per-forward balance loss and inject its gradient.

        Args:
            scores_TE: Router scores ``(T, E)`` for the forward's tokens.
            routing_map_TE: One-hot routing map ``(T, E)`` for the same tokens,
                as counted by the router.
            carrier: Tensor whose backward path carries the injected
                gradient (the router's top-k scores).
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.

        Returns:
            ``carrier`` unchanged (identity forward).
        """
        # Mark DP local for the counts arithmetic: each DP rank owns an
        # independent token stream, so DP must not be reduced; only the
        # global axes that shard the stream (CP, TP under EP) are.
        with spmd_local_context("dp"):
            if spmd_mesh_size("cp") == 1 and spmd_mesh_size("tp") == 1:
                # No axis shards the token stream, so local statistics are
                # global: the whole objective and its backward run as two
                # compiled regions with only [E] and [T, 1] tensors saved.
                loss = _MicrobatchLoadBalanceLoss.apply(
                    scores_TE, routing_map_TE, padding_mask_T, self.top_k
                )
                return self.inject(loss, carrier=carrier, denominator=denominator)
            E = scores_TE.size(-1)
            # Eq. 18: per-expert routing frequency counts_i over the forward's
            # tokens, then f_i = E * counts_i / sum_j counts_j (so
            # sum_i f_i = E).  The latter is the (E / (K T)) form with
            # T = sum_j counts_j / K, so it needs no token count, shape or mesh
            # degree and follows any masking the router applies to the map.
            # The map is cast to float before the reduction: casting a Partial
            # tensor is non-linear and rejected by spmd_types.
            local_counts_E, local_prob_sums_E = _microbatch_load_balance_local_stats(
                scores_TE,
                routing_map_TE,
                padding_mask_T,
                self.top_k,
            )
            counts_E = self._reduce_token_partials(local_counts_E)
            f_E = F.normalize(counts_E, p=1, dim=0) * E

            # Eq. 19: p_i = (1/T) sum_t s'_t,i, the per-token normalized scores
            # (normalization per ``Config.top_k``); this reduction only combines
            # token shards.
            p_E = self._reduce_token_partials(local_prob_sums_E)

            # Eq. 17: L_bal = sum_i f_i * p_i
            loss = (f_E * p_E).sum()
            return self.inject(loss, carrier=carrier, denominator=denominator)


class BatchWiseLoadBalanceLoss(AuxLoss):
    """Rolling batch-wise MoE load-balance gradient.

    On forward ``m``, routing frequencies use cumulative expert counts from
    forwards ``[0, m]`` in the current optimizer step. Normalized-score sums
    remain local to forward ``m``. Expert counts are global across DP and every
    axis that shards tokens; normalized-score sums are reduced only across
    token shards within one DP coordinate because DP gradient reduction combines
    their additive contributions.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        num_experts: int
        """Number of routed experts; sizes the rolling expert-count buffer."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_experts = config.num_experts
        self.register_buffer(
            "_cumulative_expert_counts_E",
            torch.zeros(self.num_experts, dtype=torch.float32),
            persistent=False,
        )

    def _reset_accumulators(self) -> None:
        super()._reset_accumulators()
        self._cumulative_expert_counts_E.zero_()

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        super()._init_self_buffers(buffer_device=buffer_device)
        if buffer_device is None:
            buffer_device = self._cumulative_expert_counts_E.device
        self._cumulative_expert_counts_E = torch.zeros(
            self.num_experts, dtype=torch.float32, device=buffer_device
        )

    def _accumulate_expert_counts(self, counts_E: torch.Tensor) -> torch.Tensor:
        """Add this forward's global expert counts and return the rolling sum."""
        # Counts define the non-differentiable global routing frequency, so
        # every DP coordinate must use the same value.
        global_counts_E = self._reduce_token_partials(counts_E, include_dp_axis=True)
        # The buffer is allocated at build time without an SPMD type; update it
        # outside the checker and type the snapshot like the counts it sums.
        with torch.no_grad(), spmd.no_typecheck():
            self._cumulative_expert_counts_E.add_(global_counts_E)
            cumulative_counts_E = self._cumulative_expert_counts_E.clone().to(
                global_counts_E.dtype
            )
        spmd.assert_type_like(cumulative_counts_E, global_counts_E)
        return cumulative_counts_E

    def forward(
        self,
        scores_TE: torch.Tensor,
        routing_map_TE: torch.Tensor,
        *,
        carrier: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Compute batch-wise balance and inject its router gradient."""
        E = scores_TE.size(-1)
        # Cast before summing: casting a Partial tensor is non-linear and
        # rejected by spmd_types.
        counts_E = routing_map_TE.to(scores_TE.dtype).sum(dim=0)

        # The rolling-count update is a forward side effect, and the snapshot
        # must match the original forward even if later microbatches' forwards
        # run before this one's checkpoint replay (pipeline schedules). A
        # retained torch_remat region skips the update, the count all-reduce,
        # and the snapshot read during recompute and reuses the
        # original snapshot.
        cumulative_counts_E = remat.region(
            self._accumulate_expert_counts,
            self.remat_region_name("expert_counts"),
            recompute=False,
        )(counts_E)
        remat.recompute_needs_tensor(cumulative_counts_E)
        f_E = F.normalize(cumulative_counts_E, p=1, dim=0) * E
        if spmd_mesh_size("dp") > 1:
            # f_E is identical on every DP coordinate after the count
            # all-reduce, but it weights a DP-local score contribution below.
            # Reinterpret it as Replicate so the type system permits I * V.
            # Counts are non-differentiable, so the conversion's backward
            # reduction cannot affect router gradients.
            f_E = spmd.convert(f_E, "dp", src=spmd.I, dst=spmd.R)

        # CP and TP-under-EP partition one DP coordinate's token stream. DP
        # remains local here because parameter-gradient reduction combines
        # these additive score-sum contributions across DP coordinates.
        with spmd_local_context("dp"):
            prob_sums_E = self._norm_sum_scores_over_tokens(scores_TE, padding_mask_T)
            prob_sums_E = self._reduce_token_partials(prob_sums_E)
            loss = (f_E * prob_sums_E).sum()
            return self.inject(loss, carrier=carrier, denominator=denominator)


class MoE(FeedForward):
    """Mixture of Experts layer.

    The forward pass proceeds as:
    1. Router computes expert assignments.
    2. RoutedExperts.forward() enters a local SPMD region, then handles:
       a. dispatch (TokenDispatcher) — reorder tokens by expert assignment.
          With EP, also performs all-to-all communication to send tokens
          to expert-owning ranks.
       b. expert computation (W13, activation, and W2 on local tensors)
       c. combine (TokenDispatcher) — reverse the dispatch reordering.
          - LocalTokenDispatcher (no EP): score-weighted gather-sum only.
          - AllToAll: all-to-all communication, then the same gather-sum.
          - DeepEP: combine_tokens followed by backend synchronization.
          - HybridEP: synchronous combine_tokens.
    3. Shared experts compute their output.
    4. Routed and shared expert outputs are summed.

    With ``overlap_shared_experts``, step 3 runs on a side stream that waits
    for step 1, so it runs concurrently with step 2 (routing metadata,
    dispatch, expert computation, combine) on the caller stream. The caller
    stream waits for it before step 4.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(FeedForward.Config):
        num_experts: int = 8
        routed_experts: RoutedExperts.Config
        router: TokenChoiceTopKRouter.Config
        load_balance_coeff: float | None = 1e-3
        freeze_expert_bias: bool = False
        """Route with ``expert_bias_E`` but never update it: no balancing hook is registered.
        ``load_balance_coeff=None`` instead removes the bias from routing."""
        shared_experts: DenseFeedForward.Config | None = None
        overlap_shared_experts: bool = False
        """Run the shared experts on a side stream, concurrently with the routed
        experts on the caller stream. Requires shared experts, an accelerator
        device, and no activation remat.

        Autograd records the same graph in the same order as sequential
        execution; only the shared branch's stream changes. Outputs and
        gradients are therefore bitwise identical to sequential execution."""

        def __post_init__(self) -> None:
            expert_counts = {
                "moe": self.num_experts,
                "router": self.router.num_experts,
                "routed_experts": self.routed_experts.w13.group_size,
            }
            if len(set(expert_counts.values())) != 1:
                raise ValueError(
                    "MoE expert counts must match: "
                    + ", ".join(
                        f"{owner}={count}" for owner, count in expert_counts.items()
                    )
                )

    def __init__(self, config: Config):
        super().__init__()

        self.num_experts = config.num_experts
        self.routed_experts = config.routed_experts.build()
        self.router = config.router.build()
        self.shared_experts = (
            config.shared_experts.build() if config.shared_experts is not None else None
        )
        if config.overlap_shared_experts and self.shared_experts is None:
            raise ValueError("overlap_shared_experts requires shared_experts")
        self.overlap_shared_experts = config.overlap_shared_experts

        # define fields for auxiliary-loss-free load balancing (https://arxiv.org/abs/2408.15664)
        # NOTE: router.tokens_per_expert_E is accumulated in the router forward pass.
        #       expert_bias_E is updated outside the model in an optimizer step pre hook
        #       to work with gradient accumulation.
        self.load_balance_coeff = config.load_balance_coeff
        self.freeze_expert_bias = config.freeze_expert_bias
        if self.load_balance_coeff is not None:
            assert self.load_balance_coeff > 0.0
            self.register_buffer(
                "expert_bias_E",
                torch.zeros(self.num_experts, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.expert_bias_E = None

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        """
        Args:
            x_TD: Input ``(T, D)``.
            padding_mask_T: Boolean ``(T,)`` mask that is true for padding.

        Returns:
            Output ``(T, D)``.

        The MoE wrapper owns the TP transitions shared across its router,
        routed-expert, and shared-expert branches. Routed expert computation
        runs in a local SPMD region. When EP internally sequence-shards tokens
        across TP, the caller must provide a TP-divisible token count.
        """
        (
            routed_x_TD,
            routed_padding_mask_T,
        ) = self._maybe_shard_routed_branch_inputs_across_tp(x_TD, padding_mask_T)

        # topk scores and expert IDs have shape (T, K); the routing map (T, E)
        # marks the experts each token is routed to (built inside the router).
        (topk_scores_TK, topk_expert_ids_TK, routing_map_TE,) = self.router(
            routed_x_TD,
            self.expert_bias_E,
            padding_mask_T=routed_padding_mask_T,
            aux_loss_denominator=aux_loss_denominator,
            **router_kwargs,
        )

        shared_experts_start = self._record_shared_experts_start(x_TD)
        out_TD = self.routed_experts(
            routed_x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            routing_map_TE,
            padding_mask_T=routed_padding_mask_T,
        )
        return self._add_shared_experts_and_reduce_across_tp(
            out_TD, x_TD, shared_experts_start=shared_experts_start
        )

    def _record_shared_experts_start(self, x_TD: torch.Tensor) -> torch.Event | None:
        """Mark where overlapped shared experts start on the caller stream.

        Call this after the router and immediately before the routed experts.
        The shared experts then start with the routed experts' first kernels
        (dispatch metadata, EP communication, and its synchronization) instead
        of competing with the router for the GPU.

        Returns:
            An event on the caller stream, or ``None`` when the shared experts
            run sequentially on the caller stream.
        """
        if not self.overlap_shared_experts:
            return None
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is None or x_TD.device.type != accelerator.type:
            raise ValueError(
                "overlap_shared_experts requires an accelerator device, got "
                f"{x_TD.device}"
            )
        return torch.accelerator.current_stream(x_TD.device).record_event()

    def _forward_shared_experts(
        self, x_TD: torch.Tensor, start: torch.Event | None
    ) -> torch.Tensor:
        """Run the shared experts sequentially, or overlapped from ``start``.

        The overlapped call is enqueued after the routed branch, so autograd
        records and replays the same graph as sequential execution. Backward
        runs each node on its forward stream, and the shared nodes, recorded
        last, run first: the side stream starts the shared backward as the
        caller stream starts the routed backward.

        Args:
            x_TD: The MoE input.
            start: Event from ``_record_shared_experts_start``.
        """
        assert self.shared_experts is not None
        if start is None:
            return self.shared_experts(x_TD)
        caller = torch.accelerator.current_stream(x_TD.device)
        stream = _shared_experts_stream(x_TD.device)
        stream.wait_event(start)
        with stream:
            shared_TD = self.shared_experts(x_TD)
        caller.wait_stream(stream)
        # Each tensor's memory returns to its allocating stream's pool. Keep it
        # from reuse until the other stream's work enqueued before the free
        # completes: x_TD can be freed after shared-stream backward reads it,
        # and shared_TD after caller-stream consumers read it.
        x_TD.record_stream(stream)
        shared_TD.record_stream(caller)
        return shared_TD

    def _add_shared_experts_and_reduce_across_tp(
        self,
        routed_out_TD: torch.Tensor,
        x_TD: torch.Tensor,
        *,
        shared_experts_start: torch.Event | None,
    ) -> torch.Tensor:
        """Add the shared experts' output of ``x_TD`` to the routed output and
        materialize the MoE output across TP.

        Args:
            routed_out_TD: The routed branch's output, of the routed tokens.
            x_TD: The MoE input.
            shared_experts_start: Event from ``_record_shared_experts_start``.
        """
        if self.shared_experts is not None and is_in_batch_invariant_mode():
            # Adding a token's routed output to its TP rank's shared-expert partial
            # sum (below) makes the reduced sum depend on which rank owns the token,
            # which moves with the token count. Reduce the routed output (exact: the
            # other ranks add zeros) and the shared partials separately, then add:
            # one more all-reduce with EP over TP.
            routed_out_TD = self._maybe_all_reduce_moe_output_across_tp(
                self._maybe_zero_fill_routed_output_to_tp_partial(routed_out_TD),
                region_name="tp_routed_reduction",
            )
            shared_TD = self._maybe_all_reduce_moe_output_across_tp(
                self._forward_shared_experts(x_TD, shared_experts_start)
            )
            return remat.region(
                torch.add, self.remat_region_name("shared_add"), recompute=False
            )(routed_out_TD, shared_TD)
        out_TD = self._maybe_zero_fill_routed_output_to_tp_partial(routed_out_TD)
        if self.shared_experts is not None:
            shared_TD = self._forward_shared_experts(x_TD, shared_experts_start)
            # Trailing add, always saved: it saves nothing for backward, so replay skips
            # it and its inputs need no persisting, matching checkpoint early stop.
            out_TD = remat.region(
                torch.add, self.remat_region_name("shared_add"), recompute=False
            )(out_TD, shared_TD)
        return self._maybe_all_reduce_moe_output_across_tp(out_TD)

    def _maybe_shard_routed_branch_inputs_across_tp(
        self,
        x_TD: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prepare the router and routed-expert inputs for TP token sharding.

        With EP, the routed branch consumes ``Shard(0)`` tokens across TP. Dense
        SP already provides that layout for ``x_TD``; otherwise this boundary
        explicitly shards it. The padding mask enters the MoE replicated in
        either case and is explicitly sharded here to follow the routed tokens.
        """
        if spmd_sparse_mesh() is None:
            assert (
                spmd_mesh_group(MeshAxisName.TP) is None
            ), "MoE requires expert parallelism when tensor parallelism is enabled on dense modules"
            return x_TD, padding_mask_T

        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return x_TD, padding_mask_T

        if not spmd_dense_sp_enabled():
            x_TD = spmd.redistribute(
                x_TD,
                tp_group,
                src=spmd.I,
                dst=spmd.S(0),
                backward_options={"op_dtype": x_TD.dtype},
            )
        # The padding mask is replicated even when SP has already sharded x_TD.
        if padding_mask_T is not None:
            padding_mask_T = spmd.redistribute(
                padding_mask_T,
                tp_group,
                src=spmd.R,
                dst=spmd.S(0),
                backward_options={"op_dtype": padding_mask_T.dtype},
            )
        return x_TD, padding_mask_T

    def _maybe_zero_fill_routed_output_to_tp_partial(
        self, routed_output_TD: torch.Tensor
    ) -> torch.Tensor:
        """Convert the routed token shard to a TP partial without communication.

        With EP enabled and dense SP disabled, each TP rank computes only its
        ``Shard(0)`` of routed tokens, while the shared expert produces a
        ``Partial`` contribution over all tokens. Zero-filling positions owned
        by other TP ranks converts the routed output to the same ``Partial``
        representation. The two branches can then be added locally and kept
        partial until one final all-reduce materializes the complete MoE output.
        """
        if spmd_sparse_mesh() is None or spmd_dense_sp_enabled():
            return routed_output_TD

        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return routed_output_TD
        # The zero-fill reads the routed output with bare ops.
        remat.recompute_needs_tensor(routed_output_TD)
        return spmd.redistribute(
            routed_output_TD,
            tp_group,
            src=spmd.S(0),
            dst=spmd.P,
            backward_options={"op_dtype": routed_output_TD.dtype},
        )

    def _maybe_all_reduce_moe_output_across_tp(
        self, out_TD: torch.Tensor, *, region_name: str = "tp_output_reduction"
    ) -> torch.Tensor:
        """Reduce a TP-partial MoE output when dense SP is disabled.

        Args:
            region_name: The reduction's remat region.
        """
        if spmd_dense_sp_enabled():
            return out_TD
        tp_group = spmd_mesh_group(MeshAxisName.TP)
        if tp_group is None:
            return out_TD
        # This reduction needs a standalone region: routed token combine and
        # shared/routed branch addition separate it from either w2 computation.
        out_TD = remat.region(
            spmd.redistribute,
            self.remat_region_name(region_name),
            recompute=self.remat_should_recompute(region_name),
        )(
            out_TD,
            tp_group,
            src=spmd.P,
            dst=spmd.I,
            backward_options={"op_dtype": out_TD.dtype},
        )
        return out_TD

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # After ``to_empty()``, the existing buffer records the target device.
            # Reinitialize MoE buffers there when no explicit buffer device is passed.
            buffer_device = self.router.tokens_per_expert_E.device

        with torch.device(buffer_device):
            if self.load_balance_coeff is not None:
                self.expert_bias_E = torch.zeros(
                    self.router.num_experts,
                    dtype=torch.float32,
                )


class _MoERouterLike(Protocol):
    tokens_per_expert_E: torch.Tensor  # noqa: N815


class _MoELike(Protocol):
    load_balance_coeff: float | None
    freeze_expert_bias: bool
    expert_bias_E: torch.Tensor  # noqa: N815
    router: _MoERouterLike


def register_moe_load_balancing_hook(
    optimizers: Optimizer,
    model_parts: list[nn.Module],
    parallelism_context: ParallelismContext,
) -> None:
    """Register an optimizer step pre-hook for MoE auxiliary-loss-free load balancing.

    This function checks if MoE load balancing is enabled and, if so, registers
    a hook that updates expert biases before each optimizer step.

    Args:
        optimizers: The optimizers container to register the hook on.
        model_parts: List of model parts that may contain MoE layers.
        parallelism_context: Parallel dimensions for distributed communication.
    """

    def _iter_moe_layers(
        model_parts: list[nn.Module],
    ) -> Iterator[tuple[nn.Module, _MoELike]]:
        for model_part in model_parts:
            # MTP decoder blocks live in ``mtp_layers`` after FSDP wrapping;
            # they are only temporarily inserted into ``layers`` while FSDP
            # is applied. Keep both containers in the runtime hook so MTP
            # expert bias and usage counters receive the same update as the
            # main decoder layers.
            layer_containers = [model_part.get_submodule("layers")]
            mtp_layers = getattr(model_part, "mtp_layers", None)
            if mtp_layers is not None:
                layer_containers.append(mtp_layers)
            for layers in layer_containers:
                assert isinstance(layers, (nn.ModuleDict, nn.ModuleList))
                for transformer_block in layers.children():
                    for moe in transformer_block.children():
                        if isinstance(moe, MoE):
                            yield transformer_block, cast(_MoELike, moe)

    # for MoE auxiliary-loss-free load balancing
    def _update_expert_bias(
        model_parts: list[nn.Module],
        parallelism_context: ParallelismContext,
    ):
        loss_mesh = parallelism_context.get_optional_mesh("loss")
        # TODO: Currently this sync is blocking (thus exposed) and happens on the
        # default compute stream. Need to assess if this is OK performance-wise.
        tokens_per_expert_E_list = []
        for _, moe in _iter_moe_layers(model_parts):
            tokens_per_expert_E_list.append(moe.router.tokens_per_expert_E)

        if not tokens_per_expert_E_list:
            return

        tokens_per_expert_E_by_layer = torch.vstack(tokens_per_expert_E_list)

        if parallelism_context.ep_enabled and parallelism_context.tp > 1:
            torch.distributed.all_reduce(
                tokens_per_expert_E_by_layer,
                group=parallelism_context.get_dense_tp_mesh().get_group(),
            )
        if loss_mesh is not None:
            torch.distributed.all_reduce(
                tokens_per_expert_E_by_layer,
                group=loss_mesh.get_group(),
                op=torch.distributed.ReduceOp.SUM,
            )
        moe_layer_idx = 0
        with torch.no_grad():
            for _transformer_block, moe in _iter_moe_layers(model_parts):
                load_balance_coeff = moe.load_balance_coeff
                assert load_balance_coeff is not None

                tokens_per_expert_E = tokens_per_expert_E_by_layer[
                    moe_layer_idx
                ].float()
                moe_layer_idx += 1

                # update the expert bias
                # this is not exactly the same as https://arxiv.org/pdf/2408.15664 proposed
                expert_bias_delta_E = load_balance_coeff * torch.sign(
                    tokens_per_expert_E.mean() - tokens_per_expert_E
                )
                expert_bias_delta_E = expert_bias_delta_E - expert_bias_delta_E.mean()
                moe.expert_bias_E.add_(expert_bias_delta_E)
                moe.router.tokens_per_expert_E.zero_()

    moe_layers = [moe for _transformer_block, moe in _iter_moe_layers(model_parts)]
    balanced_layers = [moe for moe in moe_layers if moe.load_balance_coeff is not None]
    if 0 < len(balanced_layers) < len(moe_layers):
        raise ValueError(
            "MoE load_balance_coeff must be configured consistently "
            "across all MoE layers. Either set it for every MoE layer "
            "or leave it unset for all MoE layers."
        )
    if _should_register_moe_balancing_hook(balanced_layers):
        optimizers.register_step_pre_hook(
            lambda *args, **kwargs: _update_expert_bias(
                model_parts, parallelism_context=parallelism_context
            )
        )


def register_moe_quantile_balancing_hook(
    optimizers: Optimizer,
    model_parts: list[nn.Module],
    parallelism_context: ParallelismContext,
) -> None:
    """Update quantile-balanced expert biases before each optimizer step."""
    moe_layers: list[tuple[MoE, QuantileBalancedTopKRouter]] = []
    for model_part in model_parts:
        for module in model_part.modules():
            if isinstance(module, MoE) and isinstance(
                module.router, QuantileBalancedTopKRouter
            ):
                moe_layers.append((module, module.router))

    if not _should_register_moe_balancing_hook(
        [cast(_MoELike, moe) for moe, _router in moe_layers]
    ):
        return

    @torch.no_grad()
    def _update_expert_bias() -> None:
        reduction_groups = []
        # With EP, the router is token-sharded on the dense TP axis even when
        # model-wide sequence parallelism is disabled.
        if parallelism_context.ep_enabled and parallelism_context.tp > 1:
            reduction_groups.append(parallelism_context.get_dense_tp_mesh().get_group())
        loss_mesh = parallelism_context.get_optional_mesh("loss")
        if loss_mesh is not None:
            reduction_groups.append(loss_mesh.get_group())

        histograms = [
            router.quantile_balancer.required_bias_histogram_EB
            for _moe, router in moe_layers
        ]
        if reduction_groups:
            reduced_histograms_LEB = torch.stack(histograms)
            for group in reduction_groups:
                torch.distributed.all_reduce(
                    reduced_histograms_LEB,
                    group=group,
                    op=torch.distributed.ReduceOp.SUM,
                )
            histograms = list(reduced_histograms_LEB.unbind())

        for histogram_EB, (moe, router) in zip(
            histograms,
            moe_layers,
            strict=True,
        ):
            expert_bias_E = moe.expert_bias_E
            assert expert_bias_E is not None
            quantile_balancer = router.quantile_balancer
            next_expert_bias_E = quantile_balancer.estimate_expert_bias(
                histogram_EB,
                expert_bias_E,
            )
            expert_bias_E.copy_(next_expert_bias_E)
            quantile_balancer.required_bias_histogram_EB.zero_()
            router.tokens_per_expert_E.zero_()

    optimizers.register_step_pre_hook(lambda *args, **kwargs: _update_expert_bias())


def _should_register_moe_balancing_hook(moe_layers: list[_MoELike]) -> bool:
    """Whether a balancing hook should update these MoE layers' expert biases.

    Example, by ``freeze_expert_bias`` on the layers:
        no layers       -> False
        all False       -> True
        all True        -> False: no hook, so no counts all-reduce
        mixed           -> ValueError
    """
    if not moe_layers:
        return False

    frozen = moe_layers[0].freeze_expert_bias
    if any(moe.freeze_expert_bias != frozen for moe in moe_layers):
        raise ValueError(
            "MoE freeze_expert_bias must be configured consistently "
            "across all MoE layers."
        )
    # TODO: frozen layers never zero router.tokens_per_expert_E (or the quantile
    # histogram). Add a zero-only hook once something else reads them.
    return not frozen
