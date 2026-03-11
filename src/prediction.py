#1. Load scaler.pkl and model.pkl files
#2. create a function to predict

import pickle
import numpy as np
import os

class Insurance_Prediction:
    def __init__(self):
        artifacts_path = os.path.join(os.path.dirname(__file__), '..', 'artifacts')
        with open(os.path.join(artifacts_path, 'scaler.pkl'),'rb') as f:
            self.scaler = pickle.load(f)
        with open(os.path.join(artifacts_path, 'model.pkl'),'rb') as f:
            self.model = pickle.load(f)

    def predict(self,Age,Annual_Income_LPA,Policy_Term_Years,Sum_Assured_Lakhs):
        input = np.array([[Age,Annual_Income_LPA,Policy_Term_Years,Sum_Assured_Lakhs]])
        scaled_input = self.scaler.transform(input)
        result = self.model.predict(scaled_input)
        return result[0]