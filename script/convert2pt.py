import logging
from ast import literal_eval

import dask
import hydra
import pandas as pd
import torch
from omegaconf import DictConfig

from msenge.convert import save_sits_msenge_label
from msenge.open import load_dataset

my_logger = logging.getLogger(__name__)


@hydra.main(config_path="../config/", config_name="convert2pt.yaml")
def convert_msenge_dataset(config: DictConfig):
    my_logger.debug(config)
    # step 1 load the dataset
    if config.path_dataframe is not None:
        df_msenge = torch.load(config.path_dataframe)

    else:
        df_msenge = load_dataset(
            dataset_path=config.dataset_path,
            list_area=config.list_area,
            year=config.year,
            sats=config.sats,
            label_dir=config.label_dir,
        )
    print(df_msenge.columns)
    print(df_msenge.index)
    df_msenge = df_msenge.reset_index()
    my_logger.debug(f"{df_msenge.head}")
    assert len(df_msenge) > 0, "Dataset empty, no file found at "
    # step 2 convert all images in the dataset and save them as pt tensor
    l_path_sits = []
    for item in range(len(df_msenge)):
        l_path_sits += [
            dask.delayed(
                save_sits_msenge_label(
                    item,
                    config.s2_bands,
                    df_msenge,
                    config.exit_dir,
                    return_label_path=True,
                ))
        ]
    with dask.config.set(scheduler="processes"):
        dask.compute(l_path_sits)


# Press the green button in the gutter to run the script.
if __name__ == "__main__":
    convert_msenge_dataset()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
