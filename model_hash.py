
import hashlib
import os


def calculate_sha256(file_path):
    """Calculate SHA-256 hash of a file."""

    if not os.path.isfile(file_path):
        return None

    sha256_hash = hashlib.sha256()

    try:
        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(4096), b""):
                sha256_hash.update(chunk)

        return sha256_hash.hexdigest()

    except OSError:
        return None


def verify_file_hash(file_path, original_hash):
    """Verify the integrity of a file."""

    current_hash = calculate_sha256(file_path)

    if current_hash is None:
        return False

    return current_hash == original_hash


def calculate_multiple_hashes(file_paths):
    """Calculate SHA-256 hashes for multiple files."""

    results = {}

    for file_path in file_paths:
        file_hash = calculate_sha256(file_path)
        results[file_path] = file_hash

    return results
