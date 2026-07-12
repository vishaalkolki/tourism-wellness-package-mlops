
import os
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

HF_TOKEN = os.getenv("GL_MLOPS_HF")
DATASET_REPO_ID = "kolkivishal/GL-containerisation-data"
REPO_TYPE = "dataset"

api = HfApi(token=HF_TOKEN)

try:
    api.repo_info(repo_id=DATASET_REPO_ID, repo_type=REPO_TYPE)
    print(f"Dataset repo '{DATASET_REPO_ID}' already exists. Using it.")
except RepositoryNotFoundError:
    print(f"Dataset repo '{DATASET_REPO_ID}' not found. Creating...")
    create_repo(repo_id=DATASET_REPO_ID, repo_type=REPO_TYPE, private=False, token=HF_TOKEN)
    print(f"Dataset repo '{DATASET_REPO_ID}' created.")

api.upload_file(
    path_or_fileobj="tourism_master/data/tourism.csv",
    path_in_repo="tourism.csv",
    repo_id=DATASET_REPO_ID,
    repo_type=REPO_TYPE,
)
print("Raw data uploaded to Hugging Face dataset space.")
