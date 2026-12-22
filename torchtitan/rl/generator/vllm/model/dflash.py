# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan's DFlash 2 draft as the model behind vLLM's DFlash 2 speculator.

vLLM owns the speculation loop: it schedules the [anchor, mask...] query blocks,
allocates and pages the draft's KV cache, verifies the drafted tokens and runs the
candidate walk. The draft forward is TorchTitan's ``DFlash2Draft``, and its attention
runs TorchTitan's paged varlen backend (PyTorch FlashAttention, non-causal over the
block), not vLLM's kernels.

vLLM selects its DFlash 2 speculator by the architecture name ``DFlash2DraftModel``,
so ``register_dflash2_draft`` registers ``VLLMDFlash2Draft`` under that name, in
place of vLLM's own ``qwen3_dflash2`` model.

Shape suffixes:
  T  context tokens (the target's new tokens)
  Q  draft query tokens
  D  hidden dim
  V  vocab
  P  top-k candidates per query token
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

from torchtitan.distributed.batch_invariant import is_in_batch_invariant_mode
from torchtitan.models.muse_glimmer.model import EmbeddingWithNorm
from torchtitan.models.muse_glimmer1_5.dflash import (
    dflash2_draft_config_from_hf,
    dflash2_state_dict_from_hf,
)
from torchtitan.rl.generator.vllm.attention.attention import VLLMInnerAttention

_DFLASH2_ARCHITECTURE = "DFlash2DraftModel"


class VLLMDFlash2Draft(nn.Module):
    """The interface vLLM's ``DFlash2Speculator`` drives, over ``DFlash2Draft``.

    ``self.model`` is the TorchTitan draft; the speculator reads
    ``self.model.candidate_selector``. ``share_target_modules`` attaches the
    TorchTitan target's token embedding as ``self.model.embed_tokens`` and its LM
    head as ``lm_head``; the draft serves only TorchTitan targets.
    """

    speculator_config_class = DFlash2SpeculatorConfig

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__()
        del prefix
        # TODO: shard the draft (and gather the vocab-sharded target head) over TP.
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("The TorchTitan DFlash 2 draft supports TP=1 only.")
        if is_in_batch_invariant_mode():
            raise ValueError(
                "The TorchTitan DFlash 2 draft is not verified batch-invariant."
            )
        speculative_config = vllm_config.speculative_config
        draft_model_config = speculative_config.draft_model_config
        hf_config = draft_model_config.hf_config
        block_size = hf_config.dflash_config["block_size"]
        if block_size != 1 + speculative_config.num_speculative_tokens:
            raise ValueError(
                f"The draft drafts blocks of {block_size} tokens; serve it with "
                f"num_speculative_tokens={block_size - 1}, got "
                f"{speculative_config.num_speculative_tokens}."
            )
        from vllm.transformers_utils.repo_utils import get_hf_file_bytes

        # TODO: support drafts that ship a trained mask embedding, as vLLM's
        # qwen3_dflash does.
        if (
            get_hf_file_bytes(
                "mask_embedding.pt",
                draft_model_config.model,
                draft_model_config.revision,
            )
            is not None
        ):
            raise ValueError("Drafts with a mask_embedding.pt are unsupported.")

        def inner_attention(window: int | None) -> VLLMInnerAttention.Config:
            return VLLMInnerAttention.Config(
                hidden_size=hf_config.hidden_size,
                num_heads=hf_config.num_attention_heads,
                num_kv_heads=hf_config.num_key_value_heads,
                head_dim=hf_config.head_dim,
                sliding_window_size=window,
            )

        self.model = dflash2_draft_config_from_hf(
            hf_config,
            inner_attention=inner_attention,
            max_context_length=vllm_config.model_config.max_model_len,
        ).build()
        self.vocab_size = hf_config.vocab_size

    def share_target_modules(self, target: nn.Module) -> None:
        """Use a TorchTitan Muse Glimmer target's token embedding, before its norm, and
        its LM head, as vLLM does for its own Muse Glimmer model."""
        embedding = target.model.tok_embeddings
        if not isinstance(embedding, EmbeddingWithNorm):
            raise ValueError(
                f"The DFlash 2 draft needs a Muse Glimmer target, got {type(target)}."
            )
        self.model.embed_tokens = embedding.embedding
        self.lm_head = target.model.lm_head

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The target's token embeddings; mask slots embed ``mask_token_id``."""
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        return self.model(inputs_embeds, positions)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``fc`` over the concatenated target hidden states."""
        return self.model.fc(hidden_states.to(self.model.fc.weight.dtype))

    def precompute_and_store_context_kv(
        self,
        context_TD: torch.Tensor,
        context_positions_T: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Write each layer's context K/V for the target's new tokens into its cache.

        ``context_slot_mapping`` is ``None`` in vLLM's dummy runs: compute, write
        nothing. A list holds one slot mapping per layer.
        """
        kv_per_layer = self.model.context_kv(context_TD, context_positions_T)
        if context_slot_mapping is None:
            return
        for i, (layer, (key, value)) in enumerate(
            zip(self.model.layers, kv_per_layer, strict=True)
        ):
            slot_mapping = (
                context_slot_mapping[i]
                if isinstance(context_slot_mapping, list)
                else context_slot_mapping
            )
            if slot_mapping is None:
                continue
            attn = layer.attention.inner_attention.vllm_attn
            attn.impl.do_kv_cache_update(attn, key, value, attn.kv_cache, slot_mapping)

    def compute_candidates(
        self, hidden_QD: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-k candidate ids from the target's head and their fp32 logits."""
        # vLLM pads the head's vocab; the padding rows are not tokens.
        logits_QV = F.linear(hidden_QD, self.lm_head.weight[: self.vocab_size])
        values_QP, ids_QP = logits_QV.topk(self.model.candidate_selector.top_k, dim=-1)
        return ids_QP, values_QP.float()

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [
            layer.attention.inner_attention.vllm_attn.layer_name
            for layer in self.model.layers
        ]

    def get_draft_attn_causal(self) -> list[bool]:
        return [False] * len(self.model.layers)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with torch.no_grad():
            self.model.load_state_dict(
                dflash2_state_dict_from_hf(dict(weights)), strict=True
            )
        return {name for name, _ in self.named_parameters()}


def register_dflash2_draft() -> None:
    """Serve ``DFlash2DraftModel`` checkpoints with ``VLLMDFlash2Draft``.

    Call before building the vLLM engine, in the engine's process. Select TorchTitan's
    attention backend for the draft with
    ``speculative_config={"attention_backend": "CUSTOM", ...}``.
    """
    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model(_DFLASH2_ARCHITECTURE, VLLMDFlash2Draft)
