import importlib.util


def needs(folder: str, packages: tuple[str, ...]) -> None:
    missing = [package for package in packages if importlib.util.find_spec(package) is None]
    if missing:
        raise ImportError(
            f"{folder} needs packages that are not installed: {', '.join(missing)}. "
            'Install them with: pip install "meta_learn_lib[runner]"'
        )
