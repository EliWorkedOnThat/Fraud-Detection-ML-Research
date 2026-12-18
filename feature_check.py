"""Which features help the model catch fraud the most? (permutation importance)

Idea: randomly shuffle one feature's values and see how much the model's score drops.
A big drop means the model depends on that feature. If only one or two features
explain almost everything, the dataset is "too easy" and those patterns should be
made to overlap more with genuine traffic.
"""
import pandas as pd
from sklearn import metrics
from sklearn.inspection import permutation_importance
from Engine import read_csv, train_and_load_data, tune_model

df = read_csv()  # same dataset Engine.py trains on
X_train, X_test, y_train, y_test = train_and_load_data(df)
clf, _ = tune_model(X_train, y_train, X_test, y_test)

prob = clf.predict_proba(X_test)[:, 1]
print(f"PR-AUC (fraud ranking quality, 1.0 = perfect): {metrics.average_precision_score(y_test, prob):.4f}\n")

result = permutation_importance(
    clf, X_test, y_test, scoring="average_precision",
    n_repeats=5, random_state=42, n_jobs=-1,
)
table = pd.DataFrame({
    "feature": X_test.columns,
    "score_drop": result.importances_mean.round(4),   # PR-AUC lost when this feature is shuffled
}).sort_values("score_drop", ascending=False)
print("Feature importance (bigger drop = the model depends on it more):")
print(table.to_string(index=False))