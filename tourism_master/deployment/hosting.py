
import os
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

HF_TOKEN = os.getenv("HF_TOKEN")
SPACE_REPO_ID = "kolkivishal/GL-containerisation"
REPO_TYPE = "space"

DEPLOYMENT_DIR = "tourism_master/deployment"
FILES_TO_UPLOAD = ["app.py", "Dockerfile", "requirements.txt", "README.md"]

api = HfApi(token=HF_TOKEN)

try:
    api.repo_info(repo_id=SPACE_REPO_ID, repo_type=REPO_TYPE)
    print(f"Space '{SPACE_REPO_ID}' already exists. Using it.")
except RepositoryNotFoundError:
    create_repo(repo_id=SPACE_REPO_ID, repo_type=REPO_TYPE, space_sdk="docker", private=False, token=HF_TOKEN)
    print(f"Space '{SPACE_REPO_ID}' created.")

for filename in FILES_TO_UPLOAD:
    local_path = os.path.join(DEPLOYMENT_DIR, filename)
    api.upload_file(path_or_fileobj=local_path, path_in_repo=filename,
                     repo_id=SPACE_REPO_ID, repo_type=REPO_TYPE)
    print(f"Uploaded {filename} to Space '{SPACE_REPO_ID}'.")

print(f"Deployment complete: https://huggingface.co/spaces/{SPACE_REPO_ID}")
