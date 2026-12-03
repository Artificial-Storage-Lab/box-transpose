from __future__ import annotations

import torch

from ._kernels._load import get_box_ext
from ._plan import PermutePlan

DEVICE = torch.device("cuda")


class BoxProfile:

    def __init__(self, plan: PermutePlan, starts: list[torch.Tensor],
                 lengths: list[torch.Tensor]):
        self.plan    = plan
        self.starts  = starts
        self.lengths = lengths

    @property
    def aux_bytes(self) -> int:
        return sum(s.nbytes + l.nbytes for s, l in zip(self.starts, self.lengths))


def profile(plan: PermutePlan) -> BoxProfile:
    starts  = []
    lengths = []
    for step in plan.steps:
        starts.append(torch.tensor(step.cycles.starts,  dtype=torch.int32, device=DEVICE))
        lengths.append(torch.tensor(step.cycles.lengths, dtype=torch.int32, device=DEVICE))
    return BoxProfile(plan, starts, lengths)


def apply_leaderless(tensor: torch.Tensor, plan: PermutePlan) -> None:
    ext = get_box_ext()
    for step in plan.steps:
        ext.box_swap_leader(tensor, step.d_pre, step.rows, step.cols, step.d_post)


def apply(tensor: torch.Tensor, box_profile: BoxProfile) -> None:
    ext = get_box_ext()
    for step, starts, lengths in zip(
            box_profile.plan.steps, box_profile.starts, box_profile.lengths):
        ext.adjacent_box_swap(
            tensor, starts, lengths,
            step.d_pre, step.rows, step.cols, step.d_post)
