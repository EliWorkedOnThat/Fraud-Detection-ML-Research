"""Kaunsa feature fraud pakadne mein sabse zyada madad karta hai? (permutation importance)

Idea: ek feature ke values ko random shuffle karo. Agar model ka score bohat gir jaye
to model us feature par bohat nirbhar hai. Agar 1-2 features hi sab kuch bata rahe hain,
to dataset "too easy" hai aur un patterns ko legit data se overlap karwana chahiye.
"""
import pandas as pd
from sklearn import metrics
from sklearn.inspection import permutation_importance
from Engine import train_and_load_data, tune_model

df = pd.read_csv("transactions.csv")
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
    "score_drop": result.importances_mean.round(4),   # shuffle karne par PR-AUC kitna gira
}).sort_values("score_drop", ascending=False)
print("Feature importance (bara drop = model us par zyada nirbhar):")
print(table.to_string(index=False))