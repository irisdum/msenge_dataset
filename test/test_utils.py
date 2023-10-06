from msenge.utils import create_image_name


def test_create_image_name():
    path = "/path/dataset/31UEQ_20200917_S2_7453_9509.tif"
    out_path = create_image_name(path)
    assert out_path == "31UEQ_S2_7453_9509.tif", f"Incorrect name {out_path}"
    print(out_path)
