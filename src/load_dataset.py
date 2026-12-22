from huggingface_hub import snapshot_download

print("Starting dataset download...")

dataset_path = snapshot_download(
    repo_id="Sowaiba01/Deepfake",
    repo_type="dataset",
    allow_patterns=["real/*.jpg", "fake/*.jpg"],
    local_dir="data/downloaded_dataset"
)

print("\nDataset downloaded successfully!")
print("Dataset location:", dataset_path)
