
import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from huggingface_hub import HfApi, hf_hub_download, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

HF_TOKEN = os.getenv("HF_TOKEN")
DATASET_REPO_ID = "kolkivishal/GL-containerisation-data"
MODEL_REPO_ID = "kolkivishal/GL-containerisation-model"

TARGET_COL = "ProdTaken"
CATEGORICAL_COLS = ["TypeofContact", "Occupation", "Gender", "ProductPitched",
                     "MaritalStatus", "Designation"]
NUMERIC_COLS = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
                 "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
                 "Passport", "PitchSatisfactionScore", "OwnCar",
                 "NumberOfChildrenVisiting", "MonthlyIncome"]

# Load train/test from HF
train_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="train.csv", repo_type="dataset", token=HF_TOKEN)
test_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="test.csv", repo_type="dataset", token=HF_TOKEN)
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train, y_train = train_df[CATEGORICAL_COLS + NUMERIC_COLS], train_df[TARGET_COL]
X_test, y_test = test_df[CATEGORICAL_COLS + NUMERIC_COLS], test_df[TARGET_COL]

# Preprocessing pipeline
numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
categorical_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
preprocessor = make_column_transformer((numeric_transformer, NUMERIC_COLS), (categorical_transformer, CATEGORICAL_COLS))

pipeline = make_pipeline(preprocessor, xgb.XGBClassifier(random_state=42, eval_metric="logloss"))
pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]
pipeline.set_params(xgbclassifier__scale_pos_weight=pos_weight)

param_grid = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5, 7],
    "xgbclassifier__learning_rate": [0.01, 0.1, 0.2],
}

mlflow.set_experiment("MLOps_experiment")

with mlflow.start_run(run_name="xgboost_gridsearch"):
    grid_search = GridSearchCV(pipeline, param_grid, scoring="f1", cv=5, n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }
    mlflow.log_params(grid_search.best_params_)
    for name, value in metrics.items():
        mlflow.log_metric(name, value)
    mlflow.sklearn.log_model(best_model, "best_model")

    print("Best params:", grid_search.best_params_)
    print("Metrics:", metrics)
    print(classification_report(y_test, y_pred))

# Save + register best model to HF model hub
os.makedirs("tourism_master/model_building/artifacts", exist_ok=True)
model_path = "tourism_master/model_building/artifacts/best_model.joblib"
joblib.dump(best_model, model_path)

api = HfApi(token=HF_TOKEN)
try:
    api.repo_info(repo_id=MODEL_REPO_ID, repo_type="model")
    print(f"Model repo '{MODEL_REPO_ID}' already exists. Using it.")
except RepositoryNotFoundError:
    print(f"Model repo '{MODEL_REPO_ID}' not found. Creating...")
    create_repo(repo_id=MODEL_REPO_ID, repo_type="model", private=False, token=HF_TOKEN)

api.upload_file(path_or_fileobj=model_path, path_in_repo="best_model.joblib",
                 repo_id=MODEL_REPO_ID, repo_type="model")
print("Best model registered to Hugging Face model hub.")
