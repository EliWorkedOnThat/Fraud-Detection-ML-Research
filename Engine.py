#Imports 
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.model_selection import StratifiedShuffleSplit

#Function to read data from CSV file
def read_csv():
    df = pd.read_csv("transactions.csv") #CSV to read
    print(df.head(5)) #The classes and 5 rows
    print(df.shape) #This will tell us some info about our data set number of rows and columns
    return df

#Load data and train (Random Train and Test Split)
def train_and_load_data(df):
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    X = df.drop(columns=["is_fraud", "transaction_id" , "customer_id" , "merchant_id" , "device_id"]) #Drop is_fraud and transaction_id columns as we dont want to learn from the target we want to predict it and avoid overfitting
    y = df["is_fraud"]

    categorical_cols = ["merchant_category", "channel", "entry_mode", "device_type", "home_country", "ip_country", "txn_country", "cvv_match", "avs_match"]
    X[categorical_cols] = X[categorical_cols].astype("category") #Convert all text columns to category dtype in one go so the model treats them as categories

    X["hour"] = pd.to_datetime(X["timestamp"]).dt.hour #Keep only the hour of day, fraud happens at different hours than legit spending
    X = X.drop(columns=["timestamp"]) #Drop the raw timestamp so the model cant learn specific dates

    for train_index, test_index in split.split(X, y): #Using Stratified Shuffle Split to keep the same percentage of each target class in each split to minimize random selection in train or test splits
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    return X_train, X_test, y_train, y_test     #type: ignore

#Model to use
def tune_model(X_train, y_train, X_test, y_test):
    clf = HistGradientBoostingClassifier(categorical_features= "from_dtype")
    clf.fit(X_train, y_train)
    score = clf.score(X_test, y_test)
    return clf, score

#Test run
if __name__ == "__main__":
    df = read_csv()
    X_train, X_test, y_train, y_test = train_and_load_data(df)
    clf, score = tune_model(X_train, y_train, X_test, y_test)
    print(f"Accuracy: {score:.4f}")
    print(metrics.classification_report(y_test, clf.predict(X_test), digits=3)) #Precision and recall per class, more honest than accuracy with only ~5% fraud

