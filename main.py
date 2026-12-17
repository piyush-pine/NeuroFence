
from model_hash import calculate_multiple_hashes

files = [
    "requirements.txt",
    "test_model.txt",
    "main.py",
    "missing_file.txt"
]

results = calculate_multiple_hashes(files)

print("NEUROFENCE - MULTIPLE FILE HASHING")
print("----------------------------------")

for file_path, file_hash in results.items():

    if file_hash is not None:
        print("File:", file_path)
        print("SHA-256:", file_hash)
        print("Status: SUCCESS")
    else:
        print("File:", file_path)
        print("Status: FILE NOT FOUND OR UNREADABLE")

    print("----------------------------------")
