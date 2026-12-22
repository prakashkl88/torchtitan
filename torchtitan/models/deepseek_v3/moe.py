# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch

from torchtitan.models.common.moe import TokenChoiceTopKRouter
from torchtitan.models.common.moe.moe import _topk_columns

# Shape suffix legend:
#   T = num tokens, E = num experts, G = num expert groups,
#   P = num experts per group, Q = two experts, L = num selected groups


class DeepSeekV3Router(TokenChoiceTopKRouter):
    """DeepSeek V3 router with optional group-limited expert selection."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        num_expert_groups: int | None = None
        num_limited_groups: int | None = None

        def __post_init__(self) -> None:
            if self.num_expert_groups is not None and self.num_expert_groups < 1:
                raise ValueError(
                    f"num_expert_groups must be positive, got {self.num_expert_groups}"
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_expert_groups = config.num_expert_groups
        self.num_limited_groups = config.num_limited_groups

    def _group_sizes(self, num_expert_groups: int) -> tuple[int, int]:
        """Validate the group configuration.

        Args:
            num_expert_groups: The configured number of expert groups.

        Returns:
            The number of experts per group and the number of selected groups.
        """
        if self.num_limited_groups is None:
            raise ValueError(
                "num_limited_groups must be set when num_expert_groups is set"
            )
        if self.num_experts % num_expert_groups != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by "
                f"num_expert_groups ({num_expert_groups})"
            )
        num_experts_per_group = self.num_experts // num_expert_groups
        if num_experts_per_group < 2:
            raise ValueError(
                f"num_experts_per_group ({num_experts_per_group}) must be >= 2"
            )
        return num_experts_per_group, self.num_limited_groups

    def _select_experts(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        if self.num_expert_groups is None:
            return super()._select_experts(
                scores_TE,
                expert_bias_E,
                **router_kwargs,
            )
        num_experts_per_group, num_limited_groups = self._group_sizes(
            self.num_expert_groups
        )

        scores_for_choice_TE = (
            scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
        )
        scores_TGP = scores_for_choice_TE.unflatten(
            -1, (self.num_expert_groups, num_experts_per_group)
        )
        top2_scores_TGQ = scores_TGP.topk(2, dim=-1).values
        group_scores_TG = top2_scores_TGQ.sum(dim=-1)
        selected_group_ids_TL = torch.topk(
            group_scores_TG,
            k=num_limited_groups,
            dim=-1,
            sorted=False,
        ).indices
        unselected_groups_TG = torch.ones_like(group_scores_TG, dtype=torch.bool)
        unselected_groups_TG.scatter_(-1, selected_group_ids_TL, False)
        scores_for_choice_TE = scores_TGP.masked_fill(
            unselected_groups_TG.unsqueeze(-1), float("-inf")
        ).flatten(-2)
        return torch.topk(
            scores_for_choice_TE,
            k=self.top_k,
            dim=-1,
            sorted=False,
        ).indices

    def _select_expert_columns(
        self,
        scores_TE: torch.Tensor,
        expert_bias_E: torch.Tensor | None = None,
        **router_kwargs,
    ) -> list[torch.Tensor]:
        """Select the same experts as ``_select_experts`` with row-local ops.

        Inductor fuses this form into the routing row kernel. Each group's top-2
        sum is a masked reduction over the whole row (a ``[T, G, P]`` reduction
        would be a separate kernel), groups are ranked by pairwise comparison,
        and ``_topk_columns`` picks the experts. Ties go to the lower group or
        expert index.
        """
        del router_kwargs
        scores_for_choice_TE = (
            scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
        )
        if self.num_expert_groups is None:
            return _topk_columns(scores_for_choice_TE, self.top_k)
        num_experts_per_group, num_limited_groups = self._group_sizes(
            self.num_expert_groups
        )
        group_E = (
            torch.arange(self.num_experts, device=scores_TE.device)
            // num_experts_per_group
        )
        group_scores_T1 = []
        for group in range(self.num_expert_groups):
            in_group_TE = torch.where(
                group_E == group, scores_for_choice_TE, float("-inf")
            )
            first_T1 = in_group_TE.amax(dim=-1, keepdim=True)
            # topk(2).values.sum(): the top value counts twice when it repeats.
            num_first_T1 = (in_group_TE == first_T1).sum(dim=-1, keepdim=True)
            second_T1 = torch.where(
                in_group_TE < first_T1, in_group_TE, float("-inf")
            ).amax(dim=-1, keepdim=True)
            group_scores_T1.append(
                first_T1 + torch.where(num_first_T1 > 1, first_T1, second_T1)
            )
        selected_TE = torch.zeros_like(scores_for_choice_TE, dtype=torch.bool)
        for group, score_T1 in enumerate(group_scores_T1):
            rank_T1 = torch.zeros_like(score_T1, dtype=torch.int32)
            for other, other_score_T1 in enumerate(group_scores_T1):
                if other != group:
                    beats_T1 = (
                        other_score_T1 >= score_T1
                        if other < group
                        else other_score_T1 > score_T1
                    )
                    rank_T1 = rank_T1 + beats_T1.int()
            selected_TE = selected_TE | (
                (group_E == group) & (rank_T1 < num_limited_groups)
            )
        return _topk_columns(
            torch.where(selected_TE, scores_for_choice_TE, float("-inf")),
            self.top_k,
        )
