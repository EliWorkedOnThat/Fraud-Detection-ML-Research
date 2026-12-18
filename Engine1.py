#Imports
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
from model_store import save_model, load_model
from Engine import read_csv, prepare_features, train_and_load_data #Reuse the same features and the same train/test split as Engine.py so the models are compared fairly

#Global Variables
MODEL_NAME = "fraud_model_rf" #Saved files get this prefix so they don't mix with Engine.py's models

#Random Forest can't read pandas category columns directly, so swap each category for its number (unseen or missing values become -1)
def encode_categories(X):
    X = X.copy()
    for col in X.select_dtypes("category").columns:
        X[col] = X[col].cat.codes
    return X

#Model to use
def tune_model(X_train, y_train, X_test, y_test):
    clf = RandomForestClassifier(
        n_estimators=300,    #Number of trees, more is steadier but slower
        max_depth=None,      #Let trees grow fully, min_samples_leaf stops them memorising single rows
        min_samples_leaf=2,
        n_jobs=-1,           #Use every CPU core
        random_state=42,
    )
    clf.fit(encode_categories(X_train), y_train)
    score = clf.score(encode_categories(X_test), y_test)
    return clf, score

#Fraud probability (0 to 1) for each raw transaction row, using a loaded model bundle
def predict_fraud(bundle, df):
    X = prepare_features(df, bundle["categories"])
    X = X.reindex(columns=bundle["feature_columns"]) #Same column order as training, any column the rows lack becomes missing
    return bundle["model"].predict_proba(encode_categories(X))[:, 1] #Column 1 is the probability of fraud

#Test run
if __name__ == "__main__":
    df = read_csv()
    X_train, X_test, y_train, y_test = train_and_load_data(df)
    clf, score = tune_model(X_train, y_train, X_test, y_test)
    print(f"Accuracy: {score:.4f}")

    y_pred = clf.predict(encode_categories(X_test))
    y_prob = clf.predict_proba(encode_categories(X_test))[:, 1]
    print(metrics.classification_report(y_test, y_pred, digits=3)) #Precision and recall per class, more honest than accuracy with only ~2% fraud
    print(f"PR-AUC: {metrics.average_precision_score(y_test, y_prob):.4f}") #How well fraud is ranked above legit, doesn't depend on the 50% cutoff

    #Which features the forest leaned on most
    importances = sorted(zip(X_train.columns, clf.feature_importances_), key=lambda pair: pair[1], reverse=True)
    print("Top features:")
    for col, imp in importances[:10]:
        print(f"  {col:<20} {imp:.3f}")

    path = save_model(clf, X_train, name=MODEL_NAME, metrics={"accuracy": score, "fraud_precision": metrics.precision_score(y_test, y_pred), "fraud_recall": metrics.recall_score(y_test, y_pred), "pr_auc": metrics.average_precision_score(y_test, y_prob)}) #X_train still has its category columns here so the categories get saved
    print(f"Saved model to {path}")

    bundle = load_model(name=MODEL_NAME) #Load it back to check the saved file works
    sample = df.groupby("is_fraud").sample(3, random_state=1) #3 legit and 3 fraud raw rows, as a UI would send them
    for (_, row), prob in zip(sample.iterrows(), predict_fraud(bundle, sample)):
        print(f"{row['transaction_id']}  fraud probability {prob:.1%}  (actual: {'fraud' if row['is_fraud'] else 'legit'})")
