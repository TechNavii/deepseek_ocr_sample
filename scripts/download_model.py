import os
from huggingface_hub import snapshot_download


def main():
    local_dir = os.path.join("models", "DeepSeek-OCR-local")
    os.makedirs("models", exist_ok=True)
    print("Downloading 'deepseek-ai/DeepSeek-OCR' to", local_dir)
    snapshot_download("deepseek-ai/DeepSeek-OCR", local_dir=local_dir)
    print("Done.")


if __name__ == "__main__":
    main()

