import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from msenge.display import show_count
from msenge.open import load_dataset

my_logger = logging.getLogger(__name__)


@hydra.main(config_path="../config/", config_name="split.yaml")
def split_msenge(config: DictConfig):
    all_df_info = load_dataset(
        config.dataset_path,
        config.list_area,
        config.year,
        config.sats,
        config.label_dir,
    )
    my_logger.info(all_df_info.index.is_unique)
    tot_count = show_count(all_df_info, "all_msenge_count.pdf")
    my_logger.debug(f"tot {tot_count.sort_values()}")
    my_logger.debug(f" sum {len(all_df_info)} ")
    seed = 1
    train_df = all_df_info.sample(frac=0.6, random_state=seed)

    res_train_df = all_df_info.drop(index=train_df.index, axis=0)
    my_logger.info(" all {} train {} rest {}".format(len(all_df_info),
                                                     len(train_df.index),
                                                     len(res_train_df)))
    val_df = res_train_df.sample(frac=0.4, random_state=seed)

    test_df = res_train_df.drop(index=val_df.index, axis=0)
    count_val = show_count(val_df, "val_msenge_count.pdf")
    count_test = show_count(test_df, "test_msenge_count.pdf")
    count_train = show_count(train_df, "train_msenge_count.pdf")
    print(f"train {count_train.sort_values()}")
    print(f"val {count_val.sort_values()}")
    print(f"test {count_test.sort_values()}")
    torch.save(train_df,
               Path(config.output_dir).joinpath("msenge_train_count.pt"))
    torch.save(test_df,
               Path(config.output_dir).joinpath("msenge_test_count.pt"))
    torch.save(val_df, Path(config.output_dir).joinpath("msenge_val_count.pt"))


# Press the green button in the gutter to run the script.
if __name__ == "__main__":
    split_msenge()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
