import glob
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from einops import rearrange

from msenge.dataclass import MsenGESits
from msenge.utils import create_image_name

my_logger = logging.getLogger(__name__)


def load_dataset(dataset_path: str, list_area: list, year: int, sats: int,
                 label_dir: str) -> pd.DataFrame:
    """
    Create a dataset which stores every path of the images to load a satellite image time series
    Args:
        dataset_path ():
        list_area ():
        year ():
        sats ():
        label_dir ():

    Returns:

    """
    l_df = []
    for area in list_area:
        l_ps = []
        l_s2 = glob.glob(f"{dataset_path}/{area}_{year}*_{sats}_*.tif")

        if l_s2:
            my_logger.debug(f"found {len(l_s2)} ROIs for {area}")
            sub_df = sort_path_roi(l_s2, area, year, label_dir=label_dir)

            l_ps += [sub_df]

        else:
            raise FileNotFoundError("No image found at {}".format(
                f"{dataset_path}/{area}_{year}*_{sats}_*.tif"))

        l_df += [
            pd.concat(l_ps, names=["x", "y", "area", "year", "label_path"])
        ]
        my_logger.debug(f"lps {l_ps[0].head}")
    df = pd.concat(l_df)
    my_logger.debug(f"df {df.head()}")
    # df["x"] = df.apply(lambda x: x.name[0], axis=1)
    # df["y"] = df.apply(lambda x: x.name[1], axis=1)
    # df["area"] = df.apply(lambda x: x.name[2], axis=1)
    # df["year"] = df.apply(lambda x: x.name[3], axis=1)
    return df


def open_image_msenge(
    row: pd.Series | dict,
    lband: list,
):
    """Load a .tif image with rasterio

    Args:
        row: pandas series of dict which should contains the key "doy",
            and "image_path"
        lband: list of the bands that will be loaded by rasterio

    Returns:
        Tuple with the image and the value contained in row[doy]
    """

    image_path = row["image_path"]
    print(row)
    print(row[1])

    with rasterio.open(image_path, mode="r") as dataset:
        image = dataset.read(lband, out_dtype=np.float32).transpose(1, 2, 0)
    if row[1] is not None:
        doy = convert_date_doy(row[1])
        true_doy = row[1].timetuple().tm_yday
    else:
        doy = None
        true_doy = None
    return image, doy, true_doy


def sort_path_roi(paths: list, area: str, year: int,
                  label_dir: str) -> pd.DataFrame:
    """
    Extract all the paths of the images required to build the SITS
    Args:
        paths ():
        area ():
        year ():
        label_dir ():

    Returns:

    """
    df = pd.DataFrame(columns=["path", "roi", "area", "year", "label_path"])
    for i, path in enumerate(paths):
        roi = extract_idx_patch(path)
        temp_df = pd.DataFrame(
            {
                "x":
                roi[0],
                "y":
                roi[1],
                "path":
                path,
                "area":
                area,
                "year":
                year,
                "label_path":
                extract_label_path(label_dir, area=area, x=roi[0], y=roi[1]),
            },
            index=[i],
        )

        df = pd.concat([df, temp_df], ignore_index=True)
        # df=df.sort_vaues(by=["doy"])

    df = df.groupby(["x", "y", "area", "year", "label_path"])["path"].agg(list)
    #my_logger.debug(f"groupby {df.head()}")
    return df.to_frame()


def extract_label_path(label_dir: str, area: str, x: str | int,
                       y: str | int) -> Path:
    """
    extract path of ground truth labels for a segmentation maps
    """
    path = f"{area}_GR_{x}_{y}.tif"
    return Path(label_dir).joinpath(path)


def extract_idx_patch(patch_name: str) -> [str, str]:
    l_patch_name = patch_name.split("_")
    x = l_patch_name[-2]
    y = l_patch_name[-1].split(".")[0]
    return (x, y)


def sort_image_by_doy(
    l_image_path: list,
    extract_type: str = "t2v"
):  # ensure that only one acquisition is possible per day...
    l_dict = []
    for i, image in enumerate(l_image_path):
        l_dict += [
            pd.DataFrame({
                "image_path": image,
                "date": extract_date(image)
            },
                         index=[i])
        ]
    df = pd.concat(l_dict, ignore_index=True)
    df = df.sort_values(by=["date"])
    my_logger.debug(f" df {df.head()}")
    return df.drop_duplicates(subset="date")


def extract_date(image_path: str) -> date:
    tuple_day = extract_day_from_path(image_path)
    my_logger.debug(f"tuple day {tuple_day}")
    exact_date = date(*tuple_day)

    return exact_date


def convert_date_doy(exact_date, reference_date=None):
    exact_date = np.datetime64(exact_date.strftime("%Y-%m-%d"))
    if reference_date is None:
        reference_date = np.datetime64("2014-03-03", "D")
    return (exact_date - reference_date).astype(int)


def extract_day_from_path(image_path: str) -> tuple:
    split1 = image_path.split("_201")
    year = "201"
    if len(split1) < 2:
        split1 = image_path.split("_202")
        year = "202"
        assert len(split1) >= 2, "Not able to extract the doy in {}".format(
            image_path)
    year += split1[1][0]
    month_str, day_str = split1[1][1:3], split1[1][3:5]
    return int(year), int(month_str), int(day_str)


def load_sits_msenge_label(item,
                           s2_bands: list,
                           dataset_frame: pd.DataFrame,
                           return_label_path=False) -> MsenGESits:
    """
    Load all the patch of the patch time series
    Args:
        item ():
        s2_bands ():
        dataset_frame ():
        return_label_path ():

    Returns:

    """ ""
    l_sits = dataset_frame[["path"]].iloc[item].tolist()[0]
    label_path = dataset_frame[["label_path"]].iloc[item].tolist()[0]
    sorted_image_df = sort_image_by_doy(l_sits)
    my_logger.debug(f"doy {sorted_image_df.head()}")
    result = [
        open_image_msenge(row, s2_bands)
        for index, row in sorted_image_df.iterrows()
    ]

    assert Path(label_path).exists(), "No target found at {}".format(
        label_path)
    labels, *_ = open_image_msenge(
        pd.Series({
            "image_path": label_path,
            "doy": None
        }), [1])

    l_image, l_index_doy, l_index_true_doy = zip(*result)

    sits = torch.tensor(np.stack(l_image, axis=0))
    sits = rearrange(sits, "n h w c -> n c h w")
    trg = torch.tensor(labels).type_as(sits)
    image_name = create_image_name(l_sits[0])
    if return_label_path:
        return MsenGESits(sits,
                          torch.tensor(l_index_doy),
                          torch.squeeze(trg),
                          label_path,
                          name_id=image_name,
                          true_doy=torch.tensor(l_index_true_doy))

    return MsenGESits(
        sits,
        torch.tensor(l_index_doy).type_as(sits),
        torch.squeeze(trg),
        true_doy=torch.tensor(l_index_true_doy),
        name_id=image_name,
    )
