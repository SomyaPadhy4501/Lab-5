import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "f1_model.pkl")

def predict_data(features):
    model = joblib.load(MODEL_PATH)
    input_df = pd.DataFrame(features)
    return model.predict(input_df)
