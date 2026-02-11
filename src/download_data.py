import kagglehub
import shutil
import os

DATASET = "arianazmoudeh/airbnbopendata"

path = kagglehub.dataset_download(DATASET)
print("Downloaded to:", path)

dest = "data/raw"
os.makedirs(dest, exist_ok=True)

for name in os.listdir(path):
    src_file = os.path.join(path, name)
    if os.path.isfile(src_file):
        shutil.copy2(src_file, dest)

print("Copied dataset files to:", dest)
print("Files:", os.listdir(dest))
