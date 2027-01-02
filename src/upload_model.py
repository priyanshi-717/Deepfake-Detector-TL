from huggingface_hub import HfApi

MODEL_DIR = "data/models/vit-deepfake-v1"
REPO_ID = "drishyabhandula/deepfake-detector-vit-v1"

api = HfApi()
api.create_repo(REPO_ID, repo_type="model", exist_ok=True)
api.upload_folder(folder_path=MODEL_DIR, repo_id=REPO_ID, repo_type="model")
print(f"Uploaded: https://huggingface.co/{REPO_ID}")
