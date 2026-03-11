#1. Load scaler.pkl and model.pkl files
#2. create a function to predict

import pickle
import numpy as np

class Insurance_Prediction:
    def __init__(self):
        with open('/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/artifacts/scaler.pkl','rb') as f:
            self.scaler = pickle.load(f)
        with open('/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/artifacts/model.pkl','rb') as f:
            self.model = pickle.load(f)

    def predict(self,Age,Annual_Income_LPA,Policy_Term_Years,Sum_Assured_Lakhs):
        input = np.array([[Age,Annual_Income_LPA,Policy_Term_Years,Sum_Assured_Lakhs]])
        scaled_input = self.scaler.transform(input)
        result = self.model.predict(scaled_input)
        return result[0]