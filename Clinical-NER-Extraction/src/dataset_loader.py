from pathlib import Path

from src.config import RAW_DATA_DIR


def get_dataset_path():
    """
    Returns the MACCROBAT2018 dataset folder.
    """
    return RAW_DATA_DIR / "MACCROBAT2018"


def get_text_files():
    """
    Returns all .txt files.
    """
    return sorted(get_dataset_path().glob("*.txt"))


def get_annotation_files():
    """
    Returns all .ann files.
    """
    return sorted(get_dataset_path().glob("*.ann"))