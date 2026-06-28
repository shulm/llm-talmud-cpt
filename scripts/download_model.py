from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen3-1.7B"
local_dir = "./Qwen3-1.7B"

# Download the model snapshot
snapshot_download(repo_id=model_id, local_dir=local_dir)

print(f"Model {model_id} downloaded to {local_dir}")

