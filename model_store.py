#Save and load trained models together with everything needed to use them again
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import sklearn

MODEL_DIR = Path(__file__).parent / "models" #All saved models live in a models folder next to this file


#Save the model plus the info needed to prepare new data the same way as training data
def save_model(clf, X_train, metrics=None, name="fraud_model"): #name keeps each model type in its own set of files
    MODEL_DIR.mkdir(exist_ok=True)
    bundle = {
        "model": clf,
        "feature_columns": list(X_train.columns), #Column order the model was trained on
        "categories": {col: X_train[col].cat.categories.tolist() #Every category seen in training, so a single new row gets the same encoding
                       for col in X_train.columns if X_train[col].dtype == "category"},
        "metrics": metrics or {}, #Scores from the test run, handy for comparing saved models
        "sklearn_version": sklearn.__version__, #Models can break when loaded with a different sklearn version
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = MODEL_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.joblib" #Timestamped name so older models are kept, not overwritten
    joblib.dump(bundle, path)
    return path


#Load a saved model bundle, the newest one if no path is given
#Only load files you made yourself: loading a joblib file can run code hidden inside it
def load_model(path=None, name="fraud_model"):
    if path is None:
        saved = sorted(MODEL_DIR.glob(f"{name}_2*.joblib")) #Timestamped names sort oldest to newest, the 2 (start of the year) stops "fraud_model" also matching "fraud_model_rf"
        if not saved:
            raise FileNotFoundError(f"No saved {name} models in {MODEL_DIR}, run its Engine script first")
        path = saved[-1]
    bundle = joblib.load(path)
    if bundle["sklearn_version"] != sklearn.__version__:
        warnings.warn(f"Model was saved with sklearn {bundle['sklearn_version']} but you have {sklearn.__version__}, retrain if predictions look off")
    return bundle
