import joblib

def save_model(model):

    joblib.dump(model, "model.pkl")

def load_model():

    return joblib.load("model.pkl")