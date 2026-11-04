"""DeepSign AI — Gradio app (runs locally and on Hugging Face Spaces).

Run with:  python app.py

Checkpoint lookup order:
    best_model.pt                        (repo root — how a Space ships it)
    outputs/checkpoints/best_model.pt    (produced by `python main.py train`)
    models/best_model.pt

Depends only on torch, torchvision, gradio, pillow and numpy — the Grad-CAM overlay is
colour-mapped in numpy rather than pulling in matplotlib.
"""

import argparse
import os
import sys

# Must come before anything that touches torch.cuda. On Hugging Face Spaces, Gradio's
# reload watcher imports `spaces`, and that package raises "CUDA has been initialized
# before importing the spaces package" if torch got there first. Absent off-Spaces.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.inference import predict_pair_images, colorize_cam, SiameseGradCAM  # noqa: E402
from src.model import SiameseEncoder  # noqa: E402
from src.transforms import get_eval_transform  # noqa: E402
from src.utils import DIST_THRESHOLD, IMG_SIZE, get_device  # noqa: E402

CHECKPOINT_CANDIDATES = (
    ("best_model.pt",),
    ("outputs", "checkpoints", "best_model.pt"),
    ("models", "best_model.pt"),
)


def load_model(device):
    ckpt_path = next(
        (p for p in (os.path.join(PROJECT_ROOT, *parts) for parts in CHECKPOINT_CANDIDATES)
         if os.path.exists(p)),
        None,
    )

    model = SiameseEncoder().to(device)
    if ckpt_path:
        # train_model saves a bare state_dict, so there is no wrapper key to unpack.
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        # Loud, because an untrained backbone still returns confident-looking numbers.
        print("WARNING: no trained checkpoint found — the encoder is ImageNet-pretrained but "
              "has NOT been trained for signature verification. Results will be meaningless. "
              "Run `python main.py train` or ship best_model.pt alongside app.py.")
    model.eval()
    return model, ckpt_path


DEVICE = get_device()
MODEL, CHECKPOINT_PATH = load_model(DEVICE)
TRANSFORM = get_eval_transform(IMG_SIZE)
GRADCAM = SiameseGradCAM(MODEL)


def _verify_impl(image_a: Image.Image, image_b: Image.Image):
    if image_a is None or image_b is None:
        return "<div style='padding:18px;color:#f59e0b'>⚠️ Please upload <b>both</b> signature images.</div>", None, None

    result = predict_pair_images(MODEL, image_a, image_b, TRANSFORM, DEVICE,
                                 threshold=DIST_THRESHOLD)

    tensor_a = TRANSFORM(image_a.convert("L")).unsqueeze(0).to(DEVICE)
    tensor_b = TRANSFORM(image_b.convert("L")).unsqueeze(0).to(DEVICE)
    # Explain the decision against signature B, not signature A in isolation.
    cam = GRADCAM.generate(tensor_a, reference_tensor=tensor_b)
    overlay = colorize_cam(cam, image_a)

    is_match = result["prediction"] == "Genuine Match"
    color = "#10b981" if is_match else "#ef4444"
    headline = "✅ GENUINE MATCH" if is_match else "❌ FORGED / NON-MATCH"
    caption = ("Signatures appear to belong to the same writer."
               if is_match else "Signatures do NOT appear to match.")

    html = f"""
    <div style="background:#1e293b;padding:20px;border-radius:12px;
                border:2px solid {color};color:#f3f4f6;text-align:center;">
      <h2 style="color:{color};margin:0 0 6px;font-size:24px;">{headline}</h2>
      <div style="color:#9ca3af;font-size:13px;margin-bottom:14px;">{caption}</div>
      <div style="display:flex;justify-content:space-around;flex-wrap:wrap;gap:10px;font-size:15px;">
        <div><b>Similarity</b><br><span style="color:#60a5fa;">{result['similarity_score']}%</span></div>
        <div><b>Confidence</b><br><span style="color:#a78bfa;">{result['confidence']}%</span></div>
        <div><b>Euclidean dist.</b><br><span style="color:#f59e0b;">{result['euclidean_distance']}</span></div>
        <div><b>Cosine sim.</b><br><span style="color:#34d399;">{result['cosine_similarity']}</span></div>
      </div>
    </div>
    """
    return html, overlay, result


# ZeroGPU Spaces refuse to start unless a module-level @spaces.GPU entry point exists
# ("No @spaces.GPU function detected during startup"). Off Spaces, `spaces` is absent and
# this is a plain function.
if spaces is not None and os.environ.get("SPACE_ID"):
    verify = spaces.GPU(_verify_impl)
else:
    verify = _verify_impl


def build_app():
    ckpt_path = CHECKPOINT_PATH
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="slate", neutral_hue="slate")
    # Gradio 6 moved `theme` from the Blocks constructor to launch(); passing it to Blocks
    # there only emits a warning and is ignored. Route it to whichever the runtime expects.
    gradio_major = int(gr.__version__.split(".")[0])
    blocks_kwargs = {} if gradio_major >= 6 else {"theme": theme}
    demo_launch_kwargs = {"theme": theme} if gradio_major >= 6 else {}
    if gradio_major >= 5:
        # Gradio 5+ defaults to SSR, which runs a Node sidecar. On Spaces that sidecar
        # shuts down immediately after boot and takes the app with it ("Stopping Node.js
        # server..."), so serve the plain Python app instead.
        demo_launch_kwargs["ssr_mode"] = False

    with gr.Blocks(title="DeepSign AI — Signature Verification", **blocks_kwargs) as demo:
        gr.Markdown(
            "# ✒️ DeepSign AI — Offline Signature Verification\n"
            "Siamese **ResNet18** trained with **contrastive loss** on the CEDAR dataset. "
            "Upload a reference signature and a questioned signature to check whether they "
            "belong to the same writer."
        )
        if ckpt_path is None:
            gr.Markdown("> ⚠️ **No trained checkpoint loaded — results are meaningless.**")

        with gr.Row():
            with gr.Column(scale=1):
                img_a_input = gr.Image(type="pil", label="📁 Reference Signature (Genuine)")
                img_b_input = gr.Image(type="pil", label="📄 Questioned Signature")
                verify_btn = gr.Button("🔍 Verify Authenticity", variant="primary")
            with gr.Column(scale=1):
                result_html = gr.HTML(label="Verification Result")
                gradcam_output = gr.Image(label="🔥 Grad-CAM — regions driving the decision")
                json_output = gr.JSON(label="Detailed metrics")

        # Pin api_name so the endpoint stays /verify regardless of the wrapped function's
        # __name__ (it becomes _verify_impl / a spaces.GPU wrapper depending on environment).
        verify_btn.click(fn=verify, inputs=[img_a_input, img_b_input],
                         outputs=[result_html, gradcam_output, json_output],
                         api_name="verify")

        gr.Markdown(
            f"---\nDecision threshold: Euclidean distance &lt; **{DIST_THRESHOLD}** on "
            "L2-normalised 256-d embeddings. Test-set AUC **0.996** on writers unseen during training."
        )

    demo.deepsign_launch_kwargs = demo_launch_kwargs
    return demo


demo = build_app()

if __name__ == "__main__":
    launch_kwargs = getattr(demo, "deepsign_launch_kwargs", {})
    if os.environ.get("SPACE_ID"):
        # On Hugging Face Spaces let Gradio use its own env config (GRADIO_SERVER_NAME is
        # 0.0.0.0 there). Forcing 127.0.0.1 here would make the Space unreachable.
        demo.launch(**launch_kwargs)
    else:
        parser = argparse.ArgumentParser(description="DeepSign AI — Gradio signature-verification UI")
        parser.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only)")
        parser.add_argument("--port", type=int, default=7860, help="port to serve on")
        parser.add_argument("--share", action="store_true",
                            help="expose a PUBLIC gradio.live tunnel — anyone with the link can use it")
        args = parser.parse_args()

        # share defaults to off: a local run stays on localhost unless explicitly opted in.
        demo.launch(server_name=args.host, server_port=args.port, share=args.share, **launch_kwargs)
