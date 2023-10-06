import glob
from pathlib import Path

import pandas as pd


def sort_path_roi(paths: list, area, year, label_dir: str):
    df = pd.DataFrame(columns=["path", "roi", "area", "year"])
    for i, path in enumerate(paths):
        roi = extract_idx_patch(path)
        temp_df = pd.DataFrame(
            {
                "x": roi[0],
                "y": roi[1],
                "path": path,
                "area": area,
                "year": year,
                "label_path": extract_label_path(
                    label_dir, area=area, x=roi[0], y=roi[1]
                ),
            },
            index=[i],
        )

        df = pd.concat([df, temp_df], ignore_index=True)
    # df=df.sort_vaues(by=["doy"])
    df = df.groupby(["x", "y", "area", "year"])["path"].agg(list)
    return df.to_frame()


def load_dataset(dataset_path, list_area, year, sats, label_dir):
    l_df = []
    for area in list_area:
        l_ps = []
        l_s2 = glob.glob(f"{dataset_path}/{area}_{year}*_{sats}_*.tif")
        if len(l_s2) > 0:
            sub_df = sort_path_roi(l_s2, area, year, label_dir=label_dir)

            l_ps += [sub_df]

        else:
            raise FileNotFoundError(
                "No image found at {}".format(
                    f"{dataset_path}/{area}_{year}*_{sats}_*.tif"
                )
            )
        l_df += [pd.concat(l_ps, names=["x", "y", "area", "year"])]
    df = pd.concat(l_df)
    df["x"] = df.apply(lambda x: x.name[0], axis=1)
    df["y"] = df.apply(lambda x: x.name[1], axis=1)
    df["area"] = df.apply(lambda x: x.name[2], axis=1)
    df["year"] = df.apply(lambda x: x.name[3], axis=1)
    # print(df)
    return df


def extract_label_path(label_dir, area, x, y):
    path = f"{area}_GR_{x}_{y}.tif"
    return Path(label_dir).joinpath(path)


def extract_idx_patch(patch_name: str):
    l_patch_name = patch_name.split("_")
    x = l_patch_name[-2]
    y = l_patch_name[-1].split(".")[0]
    return (x, y)
