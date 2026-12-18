import os
import datetime

def get_file_metadata(file_path):

    if not os.path.isfile(file_path):
        return None

    modified_time = os.path.getmtime(file_path)

    metadata = {
        "file_name": os.path.basename(file_path),
        "file_path": os.path.abspath(file_path),
        "extension": os.path.splitext(file_path)[1],
        "file_size": os.path.getsize(file_path),
        "last_modified": datetime.datetime.fromtimestamp(
            modified_time
        ).isoformat()
    }

    return metadata


# Test the function
# Test multiple files

files = files = [
    "test_model.txt",
    "requirements.txt",
    "missing_model.txt"
]
for file_path in files:
    result = get_file_metadata(file_path)

    print("\nFile:", file_path)
    print(result)
