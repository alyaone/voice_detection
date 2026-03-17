import os

dataset_path = "dataset"

labels = os.listdir(dataset_path)

for label in labels:
    folder = os.path.join(dataset_path, label)
    print(label, ":", len(os.listdir(folder)), "files")