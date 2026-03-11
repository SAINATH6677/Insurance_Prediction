#1. Load Processed Data from Precessed Folder
#2. Create ML model and train Data
#3. Save model in atifacts folder

import pickle
from sklearn.linear_model import LinearRegression

import pandas as pd

x_train = pd.read_csv('/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/processed/x_train_scaled.csv')
y_train = pd.read_csv('/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/processed/y_train.csv')
x_test = pd.read_csv('/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/processed/x_test_scaled.csv')
y_test = pd.read_csv('/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/processed/y_test.csv')

model = LinearRegression()
model.fit(x_train,y_train)

with open('/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/artifacts/model.pkl','wb') as f:
    pickle.dump(model,f)