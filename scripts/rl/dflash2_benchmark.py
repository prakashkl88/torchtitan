# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Serve Muse Glimmer 1.5 with and without its DFlash 2 drafter in vLLM and report
the speedup.

Runs the same prompts once per mode, each in its own process, and prints output
tokens per second (prefill included), the mean acceptance length (tokens emitted per
target forward) and the speedup over the same target without a drafter::

    python scripts/rl/dflash2_benchmark.py \\
        --target ./assets/hf/Muse-Glimmer-1.5-30B \\
        --draft ./assets/hf/Muse-Glimmer-1.5-30B-assistant

Modes:
  torchtitan          TorchTitan's Muse Glimmer 1.5 as the RL generator serves it
  torchtitan_dflash2  that target with TorchTitan's ``DFlash2Draft``
                      (``torchtitan/rl/generator/vllm/model/dflash.py``)
  vllm                vLLM's own Muse Glimmer model
  vllm_dflash2        that target with vLLM's own ``qwen3_dflash2`` draft; its
                      acceptance should match ``torchtitan_dflash2``'s
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import socket
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

_DEFAULT_PROMPTS = [
    "Explain how a hash map handles collisions, with a short Python example.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "What causes the seasons on Earth? Answer in three sentences.",
    "Give a step-by-step solution: a train travels 180 km in 2.5 hours. What is its "
    "average speed in m/s?",
    "List five tips for writing readable code and explain each briefly.",
    "Write a bash one-liner that counts the lines of every .py file under a "
    "directory, then explain it.",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "Implement binary search in C++ and state its time complexity.",
]
_MODES = ("torchtitan", "torchtitan_dflash2", "vllm", "vllm_dflash2")


def _measure(mode: str, args: argparse.Namespace, prompts: list[str]) -> dict[str, Any]:
    """Serve ``prompts`` in ``mode``; runs in a fresh process, so each engine gets the
    whole GPU."""
    # vLLM's DFlash 2 speculator exists only in its V2 model runner, and the
    # TorchTitan models are registered in this process, so the engine runs in it too.
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.config import PrecisionConfig
    from torchtitan.models.muse_glimmer1_5 import build_model_config
    from torchtitan.rl.generator.attention.attention import kv_page_size
    from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
    from torchtitan.rl.generator.vllm.config import VLLMCudaGraphConfig
    from torchtitan.rl.generator.vllm.model.dflash import register_dflash2_draft
    from torchtitan.rl.generator.vllm.registry import (
        register_to_vllm,
        TORCHTITAN_CONFIG_FORMAT,
        TORCHTITAN_WORKER_CLS,
        vllm_attention_backend,
    )
    from torchtitan.tools.utils import get_cuda_flash_attention_impl
    from vllm import LLM, SamplingParams
    from vllm.config import AttentionConfig
    from vllm.renderers.chat_utils import ChatCompletionMessageParam
    from vllm.v1.metrics.reader import Counter, Vector

    with open(os.path.join(args.draft, "config.json")) as f:
        block_size = json.load(f)["dflash_config"]["block_size"]
    engine_kwargs: dict[str, Any] = dict(
        model=args.target,
        max_model_len=args.max_model_len,
        max_num_seqs=len(prompts),
        disable_log_stats=False,
    )
    # TorchTitan's attention backend needs these KV pages; every mode uses them for
    # a like-for-like comparison.
    page_size = kv_page_size(get_cuda_flash_attention_impl(), batch_invariant=False)
    if page_size is not None:
        engine_kwargs["block_size"] = page_size
    if mode.startswith("torchtitan"):
        parallelism = InferenceParallelismConfig(tensor_parallel_degree=1)
        model_config = build_model_config(
            "30B", parallelism=parallelism.to_training(), seq_len=args.max_model_len
        )
        register_to_vllm(
            model_config,
            parallelism=parallelism,
            precision=PrecisionConfig(),
            checkpointer_config=CheckpointManager.Config(
                initial_load_in_hf=True,
                initial_load_path=os.path.abspath(args.target),
            ),
            model_state_dict_load_mode="cpu_prefetch",
            speculative_model=args.draft if mode.endswith("dflash2") else None,
        )
        os.environ.update(
            RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1"
        )
        with socket.socket() as free_port:
            free_port.bind(("127.0.0.1", 0))
            os.environ["MASTER_PORT"] = str(free_port.getsockname()[1])
        engine_kwargs.update(
            config_format=TORCHTITAN_CONFIG_FORMAT,
            worker_cls=TORCHTITAN_WORKER_CLS,
            distributed_executor_backend="external_launcher",
            attention_config=AttentionConfig(
                backend=vllm_attention_backend(model_config)
            ),
            compilation_config=VLLMCudaGraphConfig(
                mode="FULL"
            ).get_vllm_compilation_config(
                max_num_seqs=len(prompts),
                max_model_len=args.max_model_len,
                expert_sequence_parallel_size=1,
            ),
        )
    else:
        engine_kwargs.update(
            # Text only: the DFlash speculator takes no multimodal inputs, and this
            # skips building the target's vision tower.
            limit_mm_per_prompt={"image": 0, "video": 0},
            attention_config={"backend": "FLASH_ATTN"},
        )
    if mode.endswith("dflash2"):
        engine_kwargs["speculative_config"] = {
            "method": "dflash",
            "model": args.draft,
            "num_speculative_tokens": block_size - 1,
        }
    if mode == "torchtitan_dflash2":
        register_dflash2_draft()
        engine_kwargs["speculative_config"]["attention_backend"] = "CUSTOM"

    llm = LLM(**engine_kwargs)
    conversations: list[list[ChatCompletionMessageParam]] = [
        [{"role": "user", "content": prompt}] for prompt in prompts
    ]

    def generate(max_tokens: int):
        return llm.chat(
            conversations,
            SamplingParams(temperature=args.temperature, max_tokens=max_tokens),
            use_tqdm=False,
        )

    def spec_decode_counts() -> tuple[int, int, list[int]]:
        drafts, accepted, accepted_per_position = 0, 0, [0] * (block_size - 1)
        for metric in llm.get_metrics():
            if isinstance(metric, Counter):
                if metric.name == "vllm:spec_decode_num_drafts":
                    drafts = metric.value
                elif metric.name == "vllm:spec_decode_num_accepted_tokens":
                    accepted = metric.value
            elif (
                isinstance(metric, Vector)
                and metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
            ):
                accepted_per_position = metric.values
        return drafts, accepted, accepted_per_position

    generate(max_tokens=32)
    drafts_before, accepted_before, per_position_before = spec_decode_counts()
    start = time.perf_counter()
    outputs = generate(args.max_tokens)
    seconds = time.perf_counter() - start
    drafts, accepted, per_position = spec_decode_counts()
    result: dict[str, Any] = {
        "seconds": seconds,
        "tokens": sum(len(output.outputs[0].token_ids) for output in outputs),
        "outputs": [list(output.outputs[0].token_ids) for output in outputs],
        "drafts": drafts - drafts_before,
        "accepted": accepted - accepted_before,
        "accepted_per_position": [
            after - before
            for after, before in zip(per_position, per_position_before, strict=True)
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", required=True, help="Target HF checkpoint.")
    parser.add_argument("--draft", required=True, help="DFlash2DraftModel checkpoint.")
    parser.add_argument(
        "--modes", default=",".join(_MODES), help=f"Comma-separated, from {_MODES}."
    )
    parser.add_argument("--prompts", help="JSON list of prompts; default: built-in.")
    parser.add_argument("--repeat", type=int, default=4, help="Copies of each prompt.")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args()
    modes = args.modes.split(",")
    if unknown := set(modes) - set(_MODES):
        raise ValueError(f"Unknown modes {sorted(unknown)}; choose from {_MODES}.")

    prompts = _DEFAULT_PROMPTS
    if args.prompts is not None:
        with open(args.prompts) as f:
            prompts = json.load(f)
    prompts = prompts * args.repeat

    context = multiprocessing.get_context("spawn")
    results = {}
    for mode in modes:
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
            results[mode] = executor.submit(_measure, mode, args, prompts).result()

    for mode, result in results.items():
        line = (
            f"{mode:>18}: {result['tokens']} tokens in {result['seconds']:.1f}s = "
            f"{result['tokens'] / result['seconds']:.0f} tokens/s"
        )
        if result["drafts"]:
            drafts = result["drafts"]
            line += f", acceptance length {1 + result['accepted'] / drafts:.2f}"
            per_position = " ".join(
                f"{count / drafts:.2f}" for count in result["accepted_per_position"]
            )
            line += f" (per position: {per_position})"
        base = results.get(mode.removesuffix("_dflash2"))
        if mode.endswith("_dflash2") and base is not None:
            speedup = (result["tokens"] / result["seconds"]) / (
                base["tokens"] / base["seconds"]
            )
            same = sum(
                a == b for a, b in zip(result["outputs"], base["outputs"], strict=True)
            )
            line += f", speedup {speedup:.2f}x, {same}/{len(prompts)} outputs = target alone"
        print(line)


if __name__ == "__main__":
    main()
