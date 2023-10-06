import logging
from pathlib import Path

import pandas as pd
import torch

from msenge.open import load_sits_msenge_label

my_logger = logging.getLogger(__name__)


def save_sits_msenge_label(
    item,
    s2_bands: list,
    dataset_frame: pd.DataFrame,
    exit_dir,
    return_label_path=False,
):
    msenge_data = load_sits_msenge_label(
        item, s2_bands, dataset_frame, return_label_path=return_label_path
    )
    path = Path(exit_dir).joinpath(f"{msenge_data.name_id}.pt")
    my_logger.debug(f"save image at {path}")
    torch.save(msenge_data, path)
    return path
