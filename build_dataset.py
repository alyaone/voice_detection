import os
from load_audio import load_audio
from feature_extraction import extract_features

def build_dataset(dataset_path):

    X = []
    y = []

    labels = os.listdir(dataset_path)

    for label in labels:

        folder = os.path.join(dataset_path, label)

        for file in os.listdir(folder):

            path = os.path.join(folder, file)

            signal, sr = load_audio(path)

            features = extract_features(signal, sr)

            X.append(features)
            y.append(label)

    return X, y
if __name__ == "__main__":

    dataset_path = "dataset"

    X, y = build_dataset(dataset_path)

    print("Total data:", len(X))