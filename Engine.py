#Imports
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.model_selection import StratifiedShuffleSplit
import joblib
from pathlib import Path
from model_store import save_model, load_model

#Global Variables
DROP_COLS = ["is_fraud", "transaction_id", "customer_id", "merchant_id", "device_id"] #Target and ID columns the model should not learn from
CATEGORICAL_COLS = ["merchant_category", "mcc", "channel", "entry_mode", "device_type", "home_country", "ip_country", "txn_country", "cvv_match", "avs_match"]

#Authorization columns are only known AFTER the bank decides, so a model that scores a purchase before approval must not use them (that would be data leakage)
POST_AUTH_COLS = ["auth_status", "decline_reason"]
INCLUDE_POST_AUTH = False #Set True only to experiment with a model that runs after authorization
if INCLUDE_POST_AUTH:
    CATEGORICAL_COLS = CATEGORICAL_COLS + POST_AUTH_COLS
else:
    DROP_COLS = DROP_COLS + POST_AUTH_COLS

#Dataset committed to the repo (regenerate it with: python gen_transactions.py data/synthetic_transactions_v2.csv)
DATA_PATH = Path(__file__).parent / "data" / "synthetic_transactions_v2.csv"

#Function to read data from CSV file
def read_csv(path=DATA_PATH):
    df = pd.read_csv(path) #CSV to read
    print(df.head(5)) #The classes and 5 rows
    print(df.shape) #This will tell us some info about our data set number of rows and columns
    return df

#Turn raw transaction rows into model features, used for both training and predicting so they always match
def prepare_features(df, categories=None):
    X = df.drop(columns=DROP_COLS, errors="ignore") #errors="ignore" so new rows without is_fraud still work

    for col in CATEGORICAL_COLS:
        if categories is None:
            if col in X: #Older CSVs lack newer columns like mcc, the model just trains without them
                X[col] = X[col].astype("category") #Training: learn the categories from the data
        elif col in categories: #Skip columns the saved model was never trained on
            if col not in X:
                X[col] = np.nan #Rows without this column (older data or requests) count it as missing
            X[col] = X[col].astype(pd.CategoricalDtype(categories[col])) #Predicting: reuse the saved training categories, unseen values become missing

    X["hour"] = pd.to_datetime(X["timestamp"]).dt.hour #Keep only the hour of day, fraud happens at different hours than legit spending
    X = X.drop(columns=["timestamp"]) #Drop the raw timestamp so the model cant learn specific dates
    return X

#Load data and train (Random Train and Test Split)
def train_and_load_data(df):
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    X = prepare_features(df)
    y = df["is_fraud"]

    for train_index, test_index in split.split(X, y): #Using Stratified Shuffle Split to keep the same percentage of each target class in each split to minimize random selection in train or test splits
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    return X_train, X_test, y_train, y_test     #type: ignore

#Model to use
def tune_model(X_train, y_train, X_test, y_test):
    clf = HistGradientBoostingClassifier(categorical_features= "from_dtype", random_state=42) #random_state makes every run give the same result
    clf.fit(X_train, y_train)
    score = clf.score(X_test, y_test)
    return clf, score

#Fraud probability (0 to 1) for each raw transaction row, using a loaded model bundle
def predict_fraud(bundle, df):
    X = prepare_features(df, bundle["categories"])
    X = X.reindex(columns=bundle["feature_columns"]) #Same column order as training, any column the rows lack becomes missing
    return bundle["model"].predict_proba(X)[:, 1] #Column 1 is the probability of fraud

#Test run
if __name__ == "__main__":
    df = read_csv()
    X_train, X_test, y_train, y_test = train_and_load_data(df)
    clf, score = tune_model(X_train, y_train, X_test, y_test)
    print(f"Accuracy: {score:.4f}")
    print(metrics.classification_report(y_test, clf.predict(X_test), digits=3)) #Precision and recall per class, more honest than accuracy with only ~2% fraud

    y_pred = clf.predict(X_test)
    path = save_model(clf, X_train, metrics={"accuracy": score, "fraud_precision": metrics.precision_score(y_test, y_pred), "fraud_recall": metrics.recall_score(y_test, y_pred)})
    print(f"Saved model to {path}")

    bundle = load_model() #Load it back to check the saved file works
    sample = df.groupby("is_fraud").sample(3, random_state=1) #3 legit and 3 fraud raw rows, as a UI would send them
    for (_, row), prob in zip(sample.iterrows(), predict_fraud(bundle, sample)):
        print(f"{row['transaction_id']}  fraud probability {prob:.1%}  (actual: {'fraud' if row['is_fraud'] else 'legit'})")