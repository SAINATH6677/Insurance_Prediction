#1. Load the Raw Data
#2. Identifying x and y (input and output variables)
#3. Split data into training and test sets

import pandas as pd
from sklearn.model_selection import train_test_split

def Load_and_split_data():
    data = pd.read_csv(r'/home/sainath/Documents/tekworks/day_15/Insurance_Prediction/Insurance_Pred/data/raw/insurance_data.csv')
    # print(data.head())
    x = data[['Age','Annual_Income_LPA','Policy_Term_Years','Sum_Assured_Lakhs']]
    y = data[['Annual_Premium_Thousands']]
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
    return x_train,x_test,y_train,y_test