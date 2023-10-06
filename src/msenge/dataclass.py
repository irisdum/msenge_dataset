from dataclasses import dataclass

import torch


@dataclass
class MsenGESits:
    sits: torch.Tensor
    doy: torch.Tensor
    labels: torch.Tensor
    label_path: str | None = None
    name_id: str | None = "im"
    true_doy: torch.Tensor | None = None
