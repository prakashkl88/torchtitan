# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verified DeepSeek V3 model recipes."""

from dataclasses import replace
from typing import cast

import grain.python as grain

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    ConcatThenSplitPackingConfig,
    GrainDataLoader,
    SingleDatasetConfig,
    SourceConfig,
)
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.validator import Validator
from torchtitan.config import derive, PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    apply_transforms,
    MXFP8LinearTransform,
    NVFP4GroupedLinearTransform,
    NVFP4LinearTransform,
    TokenDispatcherTransform,
)
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.distributed.storage_sharding import FullyShardConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.moe import (
    MicrobatchWiseLoadBalanceLoss,
    MoE,
    RoundRobinTokenChoiceTopKRouter,
)
from torchtitan.models.common.moe.token_dispatcher import HybridEPTokenDispatcher
from torchtitan.models.common.mtp import MTPGradientClipper, MTPLossWrapper
from torchtitan.models.deepseek_v3 import build_model_config, DeepSeekV3Model
from torchtitan.quantization.nvfp4 import nvfp4_bf16_tail_fqns, nvfp4_ffn_submodules
from torchtitan.trainer import Trainer

from torchtitan_recipes.dist_moe import dist_moe_runtime_config, require_dist_moe


def deepseek_v3_mxfp8_linear_transform(
    *,
    include_lm_head: bool = False,
) -> MXFP8LinearTransform:
    """Build the dense MXFP8 policy shared by eager and GraphTrainer recipes.

    KV up and FFN down projections have single-consumer inputs that no other
    operation retains for backward, so their columnwise MXFP8 representations
    replace duplicate BF16 storage. Shared-input and attention-output
    projections retain BF16 inputs. The language-model head is opt-in because
    some recipes intentionally keep logits on the high-precision path.
    """
    fqns = ["attention", "shared_experts", "feed_forward.w13", "feed_forward.w2"]
    if include_lm_head:
        fqns.append("lm_head")
    return MXFP8LinearTransform(
        fqns=fqns,
        linears_saving_inputs_for_backward_in_mxfp8=[
            "attention.inner_attention.wkv_b",
            "feed_forward.w2",
            "shared_experts.w2",
        ],
    )


def deepseek_v3_671b(seq_len: int | None = None) -> Trainer.Config:
    parallelism = ParallelismConfig(
        pipeline_parallel_schedule="Interleaved1F1B",
        expert_parallel_degree=2,
    )
    model_config = build_model_config(
        "671B",
        seq_len=seq_len,
        parallelism=parallelism,
    )
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_config),
            ),
        ),
        hf_assets_path="./assets/hf/DeepSeek-V3.1-Base",
        model=model_config,
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=2.2e-4)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2000,
                decay_ratio=0.8,
                decay_type="cosine",
                min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=4 * model_config.max_context_length,
            steps=10000,
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
    )


def deepseek_v3_671b_dist_moe_bf16(seq_len: int = 4096) -> Trainer.Config:
    """Build the verified 671B BF16 Dist-MoE training recipe."""
    require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform

    config = deepseek_v3_671b(seq_len=seq_len)
    config.parallelism.data_parallel_shard_degree = 128
    config.parallelism.pipeline_parallel_degree = 4
    config.parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
    config.parallelism.pipeline_parallel_layers_per_stage = 4
    config.parallelism.num_pp_microbatches = 120
    config.parallelism.expert_parallel_degree = 64
    config.parallelism.storage_sharding.defer_gradient_reduction = True
    config.model = build_model_config(
        "671B",
        seq_len=seq_len,
        parallelism=config.parallelism,
    )
    config.loss = CrossEntropyLoss.Config(
        global_vocab_size=decoder_vocab_size(config.model)
    )
    config.dataloader.max_num_documents = 32
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=2.2e-4, moment_dtype="bfloat16")]
    )
    config.training.num_tokens_per_microbatch_per_dp_rank = (
        config.model.max_context_length
    )
    config.training.num_tokens_per_train_step = 15360 * config.model.max_context_length
    config.training.disable_accelerator_graphs = False
    config.precision.dtype = "float32"
    config.precision.param_dtype = "bfloat16"
    config.precision.reduce_dtype = "bfloat16"
    config.activation_remat = None
    config.override.imports = [
        "torchtitan_recipes.overrides.fused_mla.fused_mla",
        "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu",
    ]
    config.dist_moe_runtime = dist_moe_runtime_config(scratch_capacity_factor=4.0)
    return apply_transforms(config, [DistMoeTransform()])


def _deepseek_v3_671b_dist_moe_mxfp8(
    config: Trainer.Config,
    *,
    seq_len: int,
    pp_degree: int,
    num_mtp_layers: int,
    balanced_routing: bool,
) -> Trainer.Config:
    """Apply the 256-GPU MXFP8 Dist-MoE training contract and transform the model.

    ``deepseek_v3_671b_dist_moe_mxfp8`` and the MLPerf recipes share this
    contract: the model, pipeline split, objective, optimizer, precision,
    accelerator graphs and Dist-MoE capacity. ``config`` supplies everything
    else -- data labeled for ``num_mtp_layers``, validation, checkpointing,
    steps, seed, Hugging Face assets and override imports -- and must already
    hold those values, because ``apply_transforms`` re-validates the config.

    Attention stays the model's varlen backend here. It is what accelerator
    graphs need with a bounded document capacity, and the recipes' attention
    overrides (fused MLA, or the MLPerf dense causal SDPA for one continuous
    row per microbatch) each replace a plain causal varlen leaf.

    Args:
        config: ``deepseek_v3_671b`` config with the caller's fields set.
        seq_len: Tokens per row; a microbatch is one row and a step 15360 rows.
        pp_degree: Pipeline degree; the 16 stages give VPP ``16 / pp_degree``
            and the remaining 256 GPUs form the data-parallel degree.
        num_mtp_layers: MTP depth. With MTP, the last stage also holds the MTP
            layers and the embedding replica they read, the loss adds the MTP
            objective at scale 0.1 and the clipper counts the replica once.
        balanced_routing: Route round-robin with exact balance instead of the
            learned router, for performance measurements. The sequence balance
            loss is still computed from the unbiased router scores.
    """
    dist_moe = require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform

    global_batch_size = 15360
    lr = 2.3238e-5
    dp_degree = 256 // pp_degree
    config.parallelism = ParallelismConfig(
        data_parallel_shard_degree=dp_degree,
        storage_sharding=FullyShardConfig(defer_gradient_reduction=True),
        pipeline_parallel_degree=pp_degree,
        pipeline_parallel_schedule="Interleaved1F1B",
        num_pp_microbatches=global_batch_size // dp_degree,
        pipeline_parallel_max_outstanding_sends=16,
        expert_parallel_degree=64,
        # 16 stages of four decoder layers: the first adds the embedding, the
        # last holds layer 60, the head, and with MTP the MTP layers and the
        # embedding replica they require there.
        pipeline_parallel_module_fqns_per_model_part=[
            ["tok_embeddings", *[f"layers.{i}" for i in range(4)]],
            *[
                [f"layers.{i}" for i in range(start, start + 4)]
                for start in range(4, 60, 4)
            ],
            [
                "layers.60",
                "norm",
                "lm_head",
                *[f"mtp_layers.{i}" for i in range(num_mtp_layers)],
                *(["tok_embeddings"] if num_mtp_layers else []),
            ],
        ],
    )
    model = build_model_config(
        "671B",
        seq_len=seq_len,
        parallelism=config.parallelism,
        num_mtp_layers=num_mtp_layers,
        attn_backend="varlen",
    )
    # Score, select, weight and count routed tokens in compiled router regions.
    model.local_compile.regions.append("router")
    for _, moe, _, _ in model.traverse(MoE.Config):
        moe.router.aux_loss = MicrobatchWiseLoadBalanceLoss.Config(
            coeff=0.01, top_k=moe.router.top_k
        )
        if balanced_routing:
            moe.router = derive(moe.router, RoundRobinTokenChoiceTopKRouter.Config)
    config.model = model
    adamw = AdamW.Config(
        pattern=r".*",
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.033,
        moment_dtype="bfloat16",
    )
    config.optim = Optim.Config(
        optimizer=OptimizersContainer.Config(
            optimizers=[
                replace(
                    adamw,
                    pattern=r"(?:^|\.)(?:[^.]*norm\.weight|bias)$",
                    weight_decay=0.0,
                ),
                adamw,
            ]
        ),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=4,
            warmup_start_factor=0.0,
            total_steps=11996,
            decay_type="cosine",
            min_lr_factor=5e-6 / lr,
        ),
    )
    loss = CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model))
    config.loss = loss
    if num_mtp_layers:
        config.loss = MTPLossWrapper.Config(mtp_scale=0.1, loss_fn=loss)
        config.optim.gradient_clipper = MTPGradientClipper.Config()
    config.training.num_tokens_per_microbatch_per_dp_rank = seq_len
    config.training.num_tokens_per_train_step = global_batch_size * seq_len
    # Enabled after construction: the config validates accelerator graphs
    # again in apply_transforms, after the Dist-MoE transform supplies the
    # CPU-sync-free token dispatch they require.
    config.training.disable_accelerator_graphs = False
    config.optim.enable_accelerator_graph = True
    config.precision = PrecisionConfig(
        dtype="float32", param_dtype="bfloat16", reduce_dtype="bfloat16"
    )
    config.activation_remat = None
    # Dist-MoE never drops tokens. Learned routing keeps saved activations for
    # 1.5x balanced routing per slot and recomputes the rest, within 4x
    # balanced scratch; balanced routing needs exactly 1x of both.
    config.dist_moe_runtime = dist_moe_runtime_config(
        scratch_capacity_factor=1.0 if balanced_routing else 4.0,
        activation_slot_capacity_factor=1.0 if balanced_routing else 1.5,
    )
    # MXFP8 rejects selectors that match no linear, so eh_proj is listed only
    # when the model has MTP layers.
    mtp_fqns = ["eh_proj"] if num_mtp_layers > 0 else []
    return apply_transforms(
        config,
        [
            # Dense MXFP8 on attention, FFNs, shared experts, the head and the
            # MTP eh_proj. Inputs no other op retains for backward (KV up, FFN
            # down, eh_proj's enorm/hnorm concat) are saved in MXFP8.
            MXFP8LinearTransform(
                fqns=[
                    "attention",
                    "shared_experts",
                    "feed_forward.w13",
                    "feed_forward.w2",
                    "lm_head",
                    *mtp_fqns,
                ],
                linears_saving_inputs_for_backward_in_mxfp8=[
                    "attention.inner_attention.wkv_b",
                    "feed_forward.w2",
                    "shared_experts.w2",
                    *mtp_fqns,
                ],
            ),
            DistMoeTransform(
                expert_precision="mxfp8",
                block_scaled_config=dist_moe.BlockScaledConfig(fast_math=True),
            ),
        ],
    )


def deepseek_v3_671b_dist_moe_mxfp8(
    seq_len: int = 4096, *, num_mtp_layers: int = 1
) -> Trainer.Config:
    """Build the verified 671B MXFP8 Dist-MoE training recipe.

    PP4/VPP4/DP64/EP64 on 256 GPUs with learned routing: the model,
    parallelism and runtime contract of ``deepseek_v3_671b_mtp1_pp4_mlperf``
    on the generic ``deepseek_v3_671b`` data, which packs documents into rows
    and keeps up to 32 documents of attention metadata per row. Unlike the
    BF16 recipe, it uses the explicit 16-stage split and MTP.

    Args:
        seq_len: Tokens per row.
        num_mtp_layers: MTP depth; 0 trains the main objective only, with no
            MTP stage modules (GraphTrainer has no MTP support).
    """
    config = deepseek_v3_671b(seq_len=seq_len)
    config.dataloader.max_num_documents = 32
    config.dataloader.num_mtp_layers = num_mtp_layers
    config.override.imports = [
        "torchtitan_recipes.overrides.fused_mla.fused_mla",
        "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu",
    ]
    return _deepseek_v3_671b_dist_moe_mxfp8(
        config,
        seq_len=seq_len,
        pp_degree=4,
        num_mtp_layers=num_mtp_layers,
        balanced_routing=False,
    )


def _mlperf_text_loader(
    source: SourceConfig, *, num_prefetch_microbatches: int, num_threads: int
) -> GrainDataLoader.Config:
    """Read already-aligned context rows in global index order.

    There is no tokenizer processor, packing or shuffle: row ``i`` of the
    source is global sample ``i``, and data-parallel ranks own strided rows, so
    every optimizer step consumes the same samples at any DP degree. Each row
    is one continuous causal context, so its attention metadata holds at most
    one document, a fixed shape for accelerator graphs.
    """
    return GrainDataLoader.Config(
        dataset=SingleDatasetConfig(source=source),
        max_num_documents=1,
        shuffle=False,
        map_dataset_dp_sharding="strided",
        read_options=grain.ReadOptions(
            num_threads=num_threads, prefetch_buffer_size=2 * num_threads
        ),
        num_prefetch_microbatches=num_prefetch_microbatches,
        num_mtp_layers=1,
    )


def _deepseek_v3_671b_mtp1_mlperf(
    *,
    pp_degree: int,
    balanced_routing: bool,
    training_source: SourceConfig,
    validation_source: SourceConfig,
    hf_assets_path: str,
) -> Trainer.Config:
    """Build the MLPerf DeepSeek-V3 671B training contract on 256 GPUs.

    The objective, data order, optimizer and schedule follow the MLPerf
    reference (``torchtitan/models/deepseek_v3/MTP.md`` lists them). The model,
    parallelism and runtime come from ``_deepseek_v3_671b_dist_moe_mxfp8``
    with one MTP layer; this adds the MLPerf data, validation, steps, seed,
    checkpoint and dense causal attention. Only the pipeline degree and the
    routing policy vary across the four recipes.

    Args:
        pp_degree: Pipeline degree; the 16 stages give VPP ``16 / pp_degree``
            and the remaining 256 GPUs form the data-parallel degree.
        balanced_routing: Route round-robin with exact balance instead of the
            learned router, for performance measurements.
        training_source: Indexed source of already-aligned training rows.
        validation_source: Indexed source of the 1024 validation rows.
        hf_assets_path: Warmed Hugging Face checkpoint and tokenizer directory.
    """
    seq_len = 4096
    config = deepseek_v3_671b(seq_len=seq_len)
    config.hf_assets_path = hf_assets_path
    config.dataloader = _mlperf_text_loader(
        training_source,
        # One optimizer step: 15360 rows over 256 / pp_degree DP ranks.
        num_prefetch_microbatches=15360 // (256 // pp_degree),
        num_threads=16,
    )
    config.validator = Validator.Config(
        freq=1,
        steps=1,
        num_tokens_per_step=1024 * seq_len,
        dataloader=_mlperf_text_loader(
            validation_source, num_prefetch_microbatches=2, num_threads=4
        ),
    )
    config.training.steps = 60
    config.training.accelerator_graph_warmup_steps = 1
    config.checkpointer = CheckpointManager.Config(
        initial_load_in_hf=True, load_only=True
    )
    # The seed of the first MLPerf reference run; runs override it.
    config.debug.seed = 14536
    config.metrics.log_freq = 1
    config.override.imports = [
        "torchtitan_recipes.overrides.dense_causal_sdpa.dense_causal_fused_mla",
        "torchtitan_recipes.overrides.dense_causal_sdpa.unmasked_text_rows",
        "torchtitan_recipes.overrides.fused_swiglu.fused_swiglu",
    ]
    return _deepseek_v3_671b_dist_moe_mxfp8(
        config,
        seq_len=seq_len,
        pp_degree=pp_degree,
        num_mtp_layers=1,
        balanced_routing=balanced_routing,
    )


def deepseek_v3_671b_mtp1_pp4_mlperf(
    *,
    training_source: SourceConfig,
    validation_source: SourceConfig,
    hf_assets_path: str,
) -> Trainer.Config:
    """MLPerf DeepSeek-V3 671B with learned routing on PP4/VPP4/DP64/EP64.

    The storage-specific sources are supplied by the caller, e.g. a
    zero-argument recipe outside TorchTitan that binds them.
    """
    return _deepseek_v3_671b_mtp1_mlperf(
        pp_degree=4,
        balanced_routing=False,
        training_source=training_source,
        validation_source=validation_source,
        hf_assets_path=hf_assets_path,
    )


def deepseek_v3_671b_mtp1_pp4_mlperf_balanced_routing(
    *,
    training_source: SourceConfig,
    validation_source: SourceConfig,
    hf_assets_path: str,
) -> Trainer.Config:
    """``deepseek_v3_671b_mtp1_pp4_mlperf`` with exactly balanced routing."""
    return _deepseek_v3_671b_mtp1_mlperf(
        pp_degree=4,
        balanced_routing=True,
        training_source=training_source,
        validation_source=validation_source,
        hf_assets_path=hf_assets_path,
    )


def deepseek_v3_671b_mtp1_pp2_mlperf(
    *,
    training_source: SourceConfig,
    validation_source: SourceConfig,
    hf_assets_path: str,
) -> Trainer.Config:
    """MLPerf DeepSeek-V3 671B with learned routing on PP2/VPP8/DP128/EP64."""
    return _deepseek_v3_671b_mtp1_mlperf(
        pp_degree=2,
        balanced_routing=False,
        training_source=training_source,
        validation_source=validation_source,
        hf_assets_path=hf_assets_path,
    )


def deepseek_v3_671b_mtp1_pp2_mlperf_balanced_routing(
    *,
    training_source: SourceConfig,
    validation_source: SourceConfig,
    hf_assets_path: str,
) -> Trainer.Config:
    """``deepseek_v3_671b_mtp1_pp2_mlperf`` with exactly balanced routing."""
    return _deepseek_v3_671b_mtp1_mlperf(
        pp_degree=2,
        balanced_routing=True,
        training_source=training_source,
        validation_source=validation_source,
        hf_assets_path=hf_assets_path,
    )


def deepseek_v3_671b_nvfp4_ffn_mxfp8_attn(
    bf16_tail_fraction: float = 0.0, *, seq_len: int | None = None
) -> Trainer.Config:
    config = deepseek_v3_671b(seq_len=seq_len)
    model_config = cast(DeepSeekV3Model.Config, config.model)
    layer_fqns = nvfp4_bf16_tail_fqns(len(model_config.layers), bf16_tail_fraction)
    config = apply_transforms(
        config,
        [
            NVFP4LinearTransform(
                fqns=[
                    f"{layer}{submodule}"
                    for layer in layer_fqns
                    for submodule in nvfp4_ffn_submodules(model_config.layers)
                ],
            ),
            NVFP4GroupedLinearTransform(fqns=layer_fqns),
            MXFP8LinearTransform(fqns=["attention.wq", "attention.wo"]),
            TokenDispatcherTransform(
                dispatcher=HybridEPTokenDispatcher,
                # Each EP rank dispatches one CP x TP shard of a microbatch.
                num_max_tokens_per_rank=(
                    config.training.num_tokens_per_microbatch_per_dp_rank
                    // (
                        config.parallelism.context_parallel_degree
                        * config.parallelism.tensor_parallel_degree
                    )
                ),
                kwargs={"non_blocking_capacity_factor": 0.03125, "pad_multiple": 128},
            ),
        ],
    )
    config.model.local_compile.regions = ["loss"]
    return config
