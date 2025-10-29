import os
import time
from typing import Tuple

import gradio as gr
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer


MODEL_LOCAL_DIR = os.path.join("models", "DeepSeek-OCR-local")
OUTPUT_DIR = os.path.join("outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


_model = None
_tokenizer = None


def load_model() -> Tuple[AutoModel, AutoTokenizer]:
    global _model, _tokenizer
    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer

    model_path = MODEL_LOCAL_DIR
    if not os.path.isdir(model_path):
        raise RuntimeError(
            f"Model not found at '{model_path}'. Run setup to download it first."
        )

    # Force CPU and float32 for compatibility
    device = torch.device("cpu")
    dtype = torch.float32

    print("[DeepSeek-OCR] Loading tokenizer...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print("[DeepSeek-OCR] Loading model... (this can take a while)", flush=True)
    mdl = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=False,
        use_safetensors=True,
    )
    mdl = mdl.eval().to(device)
    print("[DeepSeek-OCR] Model loaded on CPU (float32).", flush=True)

    _model, _tokenizer = mdl, tok
    return _model, _tokenizer


def build_prompt(task: str, grounding: bool) -> str:
    # Prefix with <image> as required by the model
    prefix = "<image>\n"
    g = "<|grounding|>" if grounding else ""
    if task == "Free OCR":
        # With grounding off, plain OCR; with grounding on, ask to annotate.
        return f"{prefix}{g}Free OCR. "
    if task == "Convert to Markdown":
        return f"{prefix}{g}Convert the document to markdown. "
    if task == "OCR this image":
        return f"{prefix}{g}OCR this image. "
    if task == "Parse the figure":
        return f"{prefix}{g}Parse the figure. "
    # Fallback
    return f"{prefix}{g}Free OCR. "


def size_preset_to_args(preset: str):
    # Returns (base_size, image_size, crop_mode)
    mapping = {
        "Gundam (1024 base + 640 tiles)": (1024, 640, True),
        "Base (1024)": (1024, 1024, False),
        "Small (640)": (640, 640, False),
        "Tiny (512)": (512, 512, False),
        "Large (1280)": (1280, 1280, False),
    }
    return mapping.get(preset, (1024, 640, True))


def infer(image_path: str, task: str, preset: str, grounding: bool):
    if image_path is None or image_path == "":
        return "", None, None

    model, tokenizer = load_model()

    prompt = build_prompt(task, grounding)
    base_size, image_size, crop_mode = size_preset_to_args(preset)

    # Per-run output folder
    run_dir = os.path.join(OUTPUT_DIR, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    # Ensure the image is accessible as a path
    try:
        # Some inputs may be PIL; gradio sends a filepath by default when type="filepath"
        _ = Image.open(image_path).convert("RGB")
    except Exception:
        # Save to a temp file
        img = Image.fromarray(image_path)
        image_path = os.path.join(run_dir, "input.jpg")
        img.save(image_path)

    # Use the model's provided infer API (patched for CPU)
    print(f"[DeepSeek-OCR] Starting inference | task='{task}', preset='{preset}'", flush=True)
    try:
        # Use eval_mode=False so the model writes artifacts (result_with_boxes.jpg, result.mmd)
        _ = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=image_path,
            output_path=run_dir,
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
            save_results=True,
            eval_mode=False,
        )
    except Exception as e:
        print(f"[DeepSeek-OCR] Inference error: {e}", flush=True)
        return f"Error during inference: {e}", None, None
    print("[DeepSeek-OCR] Inference finished.", flush=True)

    # Load artifacts if present
    boxed_path = os.path.join(run_dir, "result_with_boxes.jpg")
    mmd_path = os.path.join(run_dir, "result.mmd")
    boxed_img = boxed_path if os.path.exists(boxed_path) else None
    mmd_text = None
    if os.path.exists(mmd_path):
        try:
            with open(mmd_path, "r", encoding="utf-8") as f:
                mmd_text = f.read()
        except Exception:
            mmd_text = None

    # If we didn't get direct text (since eval_mode=False), fall back to .mmd content
    text_out = mmd_text or ""

    return text_out, boxed_img, mmd_text


def build_ui():
    with gr.Blocks(title="DeepSeek-OCR (CPU)") as demo:
        gr.Markdown("# DeepSeek-OCR — Local CPU Gradio App\nNote: CPU inference is slow and memory-heavy (~6–12GB).")

        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(
                    label="Image",
                    type="filepath",
                    sources=["upload"],  # only file picker
                    image_mode="RGB",
                    show_download_button=False,
                )

                task = gr.Radio(
                    label="Task",
                    choices=[
                        "Free OCR",
                        "Convert to Markdown",
                        "OCR this image",
                        "Parse the figure",
                    ],
                    value="Convert to Markdown",
                )
                grounding = gr.Checkbox(
                    label="Enable grounding (draw boxes, crop figures)", value=True
                )
                preset = gr.Dropdown(
                    label="Size Preset",
                    choices=[
                        "Gundam (1024 base + 640 tiles)",
                        "Base (1024)",
                        "Small (640)",
                        "Tiny (512)",
                        "Large (1280)",
                    ],
                    value="Gundam (1024 base + 640 tiles)",
                )
                run = gr.Button("Run OCR", variant="primary")

            with gr.Column(scale=2):
                text_out = gr.Textbox(label="Recognized Text", lines=16)
                boxed = gr.Image(label="Result with Boxes")
                mmd = gr.Code(label="Result .mmd (if available)", language="markdown")

        run.click(infer, inputs=[image, task, preset, grounding], outputs=[text_out, boxed, mmd])

    return demo


if __name__ == "__main__":
    demo = build_ui()
    # Add a queue to keep UI responsive during long runs (Gradio 5 API)
    demo.queue(default_concurrency_limit=1, max_size=5)
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("PORT", 7860)),
        debug=True,
        show_error=True,
        prevent_thread_lock=False,
    )
