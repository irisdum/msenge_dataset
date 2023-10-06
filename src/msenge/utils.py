def create_image_name(old_path: str):
    old_name = old_path.split("/")[-1]
    l_names = old_name.split("_")
    l_names.pop(1)
    return ("_").join(l_names)
