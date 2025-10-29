DeepSeek-OCR Gradio (CPU)

!! There is a bug in upload image. Use drag-drop image

This repo sets up a local Gradio UI to run DeepSeek-OCR on CPU (Apple Silicon or Intel Mac). It downloads the official model from Hugging Face and applies small patches to enable CPU-only inference.

Requirements
- Python 3.12+ (3.13 works)
- ~12GB free RAM for inference (weights ~6.2GB; CPU uses float32)
- Disk space ~7GB for the model

Setup
1) Create a virtual environment and install dependencies:

```
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# PyTorch CPU wheels (Mac/Apple Silicon):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
# App + model deps
pip install -r requirements.txt
```

2) Download the model locally (first time only):

```
python scripts/download_model.py
```

3) Run the Gradio app:

```
python app.py
```

Usage
- Click the Image box to select a file. A preview is shown.
- Choose a task and a size preset. “Base (1024)” is a good default; “Large (1280)” improves quality but is slower. Enable “grounding” to draw boxes/crops.
- Click Run OCR. Results appear as text, plus a boxed overlay and a `.mmd` file (if produced) in `outputs/<timestamp>/`.

Notes
- CPU is slow. A single page can take minutes depending on size and tokens.
- The `.gitignore` excludes large model and output folders by default.
- If you have a GPU/MPS, consider enabling it for faster throughput.
