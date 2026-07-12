
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi, hf_hub_download

HF_TOKEN = os.getenv("HF_TOKEN")
DATASET_REPO_ID = "kolkivishal/GL-containerisation-data"
REPO_TYPE = "dataset"

TARGET_COL = "ProdTaken"
CATEGORICAL_COLS = ["TypeofContact", "Occupation", "Gender", "ProductPitched",
                     "MaritalStatus", "Designation"]
NUMERIC_COLS = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
                 "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
                 "Passport", "PitchSatisfactionScore", "OwnCar",
                 "NumberOfChildrenVisiting", "MonthlyIncome"]

# Load directly from HF dataset space
local_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="tourism.csv",
                              repo_type=REPO_TYPE, token=HF_TOKEN)
df = pd.read_csv(local_path)
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])
print("Raw shape:", df.shape)

# Clean: fix inconsistent category labels, drop ID column
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})
if "CustomerID" in df.columns:
    df = df.drop(columns=["CustomerID"])
print("Gender values:", df["Gender"].unique())
print("MaritalStatus values:", df["MaritalStatus"].unique())

# Split
X = df[CATEGORICAL_COLS + NUMERIC_COLS]
y = df[TARGET_COL]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
train_df = X_train.assign(**{TARGET_COL: y_train.values})
test_df = X_test.assign(**{TARGET_COL: y_test.values})

# Save locally
os.makedirs("tourism_master/model_building/data", exist_ok=True)
train_path = "tourism_master/model_building/data/train.csv"
test_path = "tourism_master/model_building/data/test.csv"
train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)
print(f"Saved train {train_df.shape} and test {test_df.shape}")

# Upload back to HF
api = HfApi(token=HF_TOKEN)
api.upload_file(path_or_fileobj=train_path, path_in_repo="train.csv",
                 repo_id=DATASET_REPO_ID, repo_type=REPO_TYPE)
api.upload_file(path_or_fileobj=test_path, path_in_repo="test.csv",
                 repo_id=DATASET_REPO_ID, repo_type=REPO_TYPE)
print("Train/test datasets uploaded to Hugging Face dataset space.")
