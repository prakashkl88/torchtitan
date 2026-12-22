# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MXFP8 activation casts and FSDP-managed weight quantization.

Tensor shape suffixes:
    M: flattened token rows
    N: output features
    K: input features
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchao.prototype.moe_training.kernels.mxfp8.quant import (
    mxfp8_quantize_2d_1x32_32x1_cutedsl,
    mxfp8_quantize_2d_1x32_cutedsl,
    mxfp8_quantize_2d_32x1_cutedsl,
)
from torchao.prototype.mx_formats.kernels import (
    mxfp8_quantize_cuda,
    triton_mx_block_rearrange,
    triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale,
)

from .._fsdp_tensor import _ShardedFSDPTensor


# Everything here is internal to the MXFP8 component; nothing is re-exported.
__all__: list[str] = []

# One E8M0 scale per 32 elements along the scaled axis, per the OCP
# microscaling spec. Weight quantization uses a *square* 32x32 tile --
# side equal to the block size is the only shape that is a valid MX
# group along both axes at once, which is what makes it transpose-
# invariant and lets FPROP and DGRAD share one qdata allocation.
_MXFP8_BLOCK_SIZE = 32
# E8M0 scale rounding shared by both GEMM operands. The 32x32 weight cast
# hardcodes RCEIL, so activation and gradient casts pin the same mode instead
# of relying on TorchAO's current default.
_MXFP8_SCALING_MODE = "rceil"
# The CuTeDSL casts write blocked scales directly but need both matrix axes to
# be multiples of the 128-row scale tile.
_CUTEDSL_ALIGNMENT = 128


def _quantize_activation(
    x_MK: torch.Tensor, *, rowwise: bool, colwise: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize an activation or output gradient into MXFP8 GEMM operands.

    Matrices whose axes are both multiples of 128 use TorchAO's CuTeDSL casts,
    which write blocked scales directly; when both operands are requested, one
    fused kernel reads the input once. Other shapes, e.g. a 64-row microbatch
    or DeepSeek-V3's 576-wide KV-A output gradient, use the CUDA cast plus a
    separate scale rearrangement, which pads only the scales to 128 rows. The
    choice is per operand, so one linear's forward and backward can differ.

    Args:
        x_MK: Contiguous 2D BF16 matrix whose row count is a multiple of 32.
        rowwise: Produce the rowwise FPROP/DGRAD operand.
        colwise: Produce the columnwise WGRAD operand.

    Returns:
        Rowwise qdata ``(M, K)`` row-major, columnwise qdata ``(M, K)``
        column-major, and their 1D blocked E8M0 scales. Unrequested outputs
        are empty tensors.
    """
    if any(size % _CUTEDSL_ALIGNMENT for size in x_MK.shape):
        row_MK, col_MK, row_scale, col_scale = mxfp8_quantize_cuda(
            x_MK, rowwise=rowwise, colwise=colwise, scaling_mode=_MXFP8_SCALING_MODE
        )
        if rowwise:
            row_scale = triton_mx_block_rearrange(row_scale)
        if colwise:
            col_scale = triton_mx_block_rearrange(col_scale)
        return row_MK, col_MK, row_scale.flatten(), col_scale.flatten()
    if rowwise and colwise:
        row_MK, row_scale, col_KM, col_scale = mxfp8_quantize_2d_1x32_32x1_cutedsl(
            x_MK, scaling_mode=_MXFP8_SCALING_MODE
        )
        # The fused kernel stores the columnwise operand row-major as (K, M);
        # its transpose is the column-major (M, K) layout the other casts return.
        return row_MK, col_KM.t(), row_scale.flatten(), col_scale.flatten()
    empty_qdata = x_MK.new_empty(0, dtype=torch.float8_e4m3fn)
    empty_scale = x_MK.new_empty(0, dtype=torch.float8_e8m0fnu)
    if rowwise:
        row_MK, row_scale = mxfp8_quantize_2d_1x32_cutedsl(
            x_MK, scaling_mode=_MXFP8_SCALING_MODE
        )
        return row_MK, empty_qdata, row_scale.flatten(), empty_scale
    col_MK, col_scale = mxfp8_quantize_2d_32x1_cutedsl(
        x_MK, scaling_mode=_MXFP8_SCALING_MODE
    )
    return empty_qdata, col_MK, empty_scale, col_scale.flatten()


@dataclass(frozen=True, slots=True)
class _MXFP8LinearOperands:
    """The independent MXFP8 tensors owned by one FSDP unshard lifetime.

    Everything here is quantized the same way: square 32x32 tiles, E4M3 qdata
    and one E8M0 scale per tile. ``swizzled`` on the scales names their memory
    layout, not their format -- they are pre-arranged into the blocked grid
    ``scaled_mm`` wants for ``SwizzleType.SWIZZLE_32_4_4``, so no rearrange is
    needed at the GEMM. Square tiles are transpose-invariant, so FPROP and
    DGRAD share one qdata allocation and differ only in scale layout.
    """

    weight_qdata_dgrad_NK: torch.Tensor  # noqa: N815
    weight_scale_fprop_swizzled: torch.Tensor
    weight_scale_dgrad_swizzled: torch.Tensor

    @property
    def weight_qdata_fprop_KN(self) -> torch.Tensor:  # noqa: N802
        return self.weight_qdata_dgrad_NK.t()


def _quantize_mxfp8_weight(weight_NK: torch.Tensor) -> _MXFP8LinearOperands:
    """Quantize a BF16 weight using fixed square 32x32 scale tiles."""
    assert _MXFP8_SCALING_MODE == "rceil", "The 32x32 weight cast is RCEIL-only"
    if weight_NK.ndim != 2:
        raise ValueError(
            "MXFP8 32x32 weight quantization requires a 2D weight, "
            f"got {weight_NK.ndim} dimensions."
        )
    if weight_NK.dtype != torch.bfloat16:
        raise ValueError(
            "MXFP8 32x32 weight quantization requires BF16 weights, "
            f"got {weight_NK.dtype}."
        )
    if any(size % _MXFP8_BLOCK_SIZE for size in weight_NK.shape):
        raise ValueError(
            "MXFP8 32x32 weight quantization requires both matrix dimensions "
            f"divisible by {_MXFP8_BLOCK_SIZE}, got {tuple(weight_NK.shape)}."
        )
    (
        weight_qdata_dgrad_NK,
        weight_scale_fprop_swizzled,
        weight_scale_dgrad_swizzled,
    ) = triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(weight_NK)
    return _MXFP8LinearOperands(
        weight_qdata_dgrad_NK=weight_qdata_dgrad_NK,
        weight_scale_fprop_swizzled=weight_scale_fprop_swizzled,
        weight_scale_dgrad_swizzled=weight_scale_dgrad_swizzled,
    )


class _LinearShardedTensorWithMXFP8Compute(_ShardedFSDPTensor):
    """The persistent BF16 linear parameter; quantizes to MXFP8 on unshard.

    This is the sharded state only. FSDP shards, all-gathers, reduces
    gradients into, and checkpoints this BF16 parameter. The MXFP8 operands it
    produces live on a ``_UnshardedFSDPTensor`` for one unshard lifetime; that
    holder is generic, so quantization is the only thing a format supplies.
    """

    def _build_operands(
        self,
        logical_tensor: torch.Tensor,
        out: _MXFP8LinearOperands | None = None,
    ) -> _MXFP8LinearOperands:
        if logical_tensor.ndim > 2 and logical_tensor.shape[-2] % _MXFP8_BLOCK_SIZE:
            raise ValueError(
                "MXFP8 requires local matrix out_features divisible by "
                f"{_MXFP8_BLOCK_SIZE}; got {logical_tensor.shape[-2]}. Adjust "
                "the Linear out_features or TP degree so quantization "
                "blocks do not span projection boundaries."
            )
        operands = _quantize_mxfp8_weight(logical_tensor.flatten(0, -2))
        if out is None:
            return operands
        out.weight_qdata_dgrad_NK.copy_(operands.weight_qdata_dgrad_NK)
        out.weight_scale_fprop_swizzled.copy_(operands.weight_scale_fprop_swizzled)
        out.weight_scale_dgrad_swizzled.copy_(operands.weight_scale_dgrad_swizzled)
        return out
