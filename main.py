from build_dataset import build_dataset
from train_model import train_model
from sklearn.model_selection import train_test_split

dataset_path = "dataset"

X, y = build_dataset(dataset_path)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

model = train_model(X_train, y_train)

print("Training selesai")