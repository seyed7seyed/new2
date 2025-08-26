# model.py
import pickle
from   sklearn.linear_model import LinearRegression

def train_model(df, feature_col, target_col, model_path="model.pkl"):
    X = df[[feature_col]]
    y = df[target_col]
    model = LinearRegression()
    model.fit(X, y)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    return model

def load_model(model_path="model.pkl"):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model

def predict(model, X):
    return model.predict(X)

