import logging

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from msenge.constant import MLP_DEFAULT_RCPARAMS

my_logger = logging.getLogger(__name__)


def show_count(df: pd.DataFrame,
               name_save: str,
               ignore_index: None | list = None):
    sum_df = df.sum(axis=0)
    sum_df = sum_df.T.sort_index()
    if ignore_index is not None:
        sum_df = sum_df.drop(ignore_index)
    my_logger.debug(f"df {sum_df.head()}")
    # with mpl.rc_context(MLP_DEFAULT_RCPARAMS):
    #     fig, ax = plt.subplots(figsize=(15, 10), layout="constrained")
    #     sum_df.plot.bar(ax=ax)
    #     fig.savefig("./images/msenge/" + name_save)
    return sum_df
