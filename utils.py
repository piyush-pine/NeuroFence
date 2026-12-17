
import os


def check_file_exists(file_path):
    """Check whether a file exists."""
    return os.path.isfile(file_path)


def get_file_size(file_path):
    """Return file size in bytes."""
    if check_file_exists(file_path):
        return os.path.getsize(file_path)

    return None


def read_text_file(file_path):
    """Read and return text from a file."""
    if not check_file_exists(file_path):
        return None

    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()
