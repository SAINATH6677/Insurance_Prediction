#1. Load Training and Tesing Dataset
#2. Scale Training Dataset
#3. save scaled data into processed folder

from turtle import pd
import pickle
from data_preprocessing import Load_and_split_data
from sklearn.preprocessing import StandardScaler
import pandas as pd

#1.
x_train, x_test, y_train, y_test = Load_and_split_data()

#2.

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#3.
pd.DataFrame(x_train_scaled).to_csv(r'/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/processed/x_train_scaled.csv', index=False)
pd.DataFrame(x_test_scaled).to_csv(r'/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/processed/x_test_scaled.csv', index=False)
pd.DataFrame(y_train).to_csv(r'/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/processed/y_train.csv', index=False)
pd.DataFrame(y_test).to_csv(r'/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/processed/y_test.csv', index=False)

with open(r'/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/artifacts/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)