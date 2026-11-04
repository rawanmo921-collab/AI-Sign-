"""DeepSign AI — standalone local desktop GUI (Tkinter, dark theme).

Run with:  .venv\\Scripts\\python.exe gui_app.py

Loads outputs/checkpoints/best_model.pt automatically, lets you pick a reference and a
test signature, and reports the verdict, similarity, confidence, Euclidean distance and
cosine similarity along with a Grad-CAM attention map computed for that specific pair.
"""

import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk

# Make `src` importable no matter where the interpreter was launched from.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch  # noqa: E402

from src.inference import predict_pair, colorize_cam, SiameseGradCAM  # noqa: E402
from src.model import SiameseEncoder  # noqa: E402
from src.transforms import get_eval_transform  # noqa: E402
from src.utils import DIST_THRESHOLD, IMG_SIZE, get_device  # noqa: E402

# Colour palette (modern dark theme)
BG_DARK = "#12141c"
CARD_BG = "#1e2230"
PANEL_BG = "#161822"
CANVAS_BG = "#181a24"
ACCENT_BLUE = "#3b82f6"
ACCENT_HOVER = "#2563eb"
SUCCESS_GREEN = "#10b981"
DANGER_RED = "#ef4444"
WARNING_AMBER = "#f59e0b"
TEXT_LIGHT = "#f3f4f6"
TEXT_MUTED = "#9ca3af"
BORDER_COLOR = "#2d3748"

PREVIEW_W, PREVIEW_H = 280, 180
CAM_H = 190


class DeepSignGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DeepSign-AI — Signature Verification System")
        self.geometry("1100x820")
        self.configure(bg=BG_DARK)
        self.minsize(1000, 760)

        self.img_a_path = None
        self.img_b_path = None
        self.model = None
        self.gradcam = None
        self.device = get_device()
        self.transform = get_eval_transform(IMG_SIZE)

        # Tk is not thread-safe and self.after() from a worker raises "main thread is not
        # in main loop". Workers push closures here; only the main thread touches widgets.
        self._ui_queue = queue.Queue()

        self._setup_styles()
        self._build_header()
        self._build_image_selection_area()
        self._build_action_button()
        self._build_results_area()

        self.after(50, self._drain_ui_queue)
        threading.Thread(target=self._load_model, daemon=True).start()

    def _drain_ui_queue(self):
        """Run queued UI updates on the main thread."""
        try:
            while True:
                self._ui_queue.get_nowait()()
        except queue.Empty:
            pass
        self.after(50, self._drain_ui_queue)

    def _post(self, fn):
        """Schedule a UI update from any thread."""
        self._ui_queue.put(fn)

    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TProgressbar", thickness=6, troughcolor=CARD_BG, background=ACCENT_BLUE)

    # ---------------------------------------------------------------- model

    def _load_model(self):
        ckpt_path = os.path.join(PROJECT_ROOT, "outputs", "checkpoints", "best_model.pt")
        if not os.path.exists(ckpt_path):
            fallback = os.path.join(PROJECT_ROOT, "best_model.pt")
            ckpt_path = fallback if os.path.exists(fallback) else ckpt_path

        if not os.path.exists(ckpt_path):
            self._post(lambda: self._set_status("● Checkpoint not found — run `python main.py train`", DANGER_RED))
            return

        try:
            model = SiameseEncoder().to(self.device)
            # train_model saves a bare state_dict via torch.save(model.state_dict(), ...),
            # so there is no "model_state_dict" wrapper key to unpack.
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self.model = model
            self.gradcam = SiameseGradCAM(model)
            self._post(lambda: self._set_status(f"● Model Loaded ({self.device.type.upper()})", SUCCESS_GREEN))
        except Exception as exc:
            self._post(lambda e=exc: self._set_status(f"● Model Load Failed: {e}", DANGER_RED))

    def _set_status(self, text, color):
        self.status_label.config(text=text, fg=color)

    # ---------------------------------------------------------------- layout

    def _build_header(self):
        header_frame = tk.Frame(self, bg=BG_DARK, pady=15)
        header_frame.pack(fill=tk.X, padx=25)  # 'padx', not 'px' — 'px' raises TclError

        tk.Label(header_frame, text="DeepSign-AI", font=("Segoe UI", 24, "bold"),
                 fg=TEXT_LIGHT, bg=BG_DARK).pack(side=tk.LEFT)
        tk.Label(header_frame, text="Siamese Neural Network Verification", font=("Segoe UI", 11),
                 fg=TEXT_MUTED, bg=BG_DARK).pack(side=tk.LEFT, padx=15, pady=(8, 0))

        self.status_label = tk.Label(header_frame, text="● Loading Model...", font=("Segoe UI", 10, "bold"),
                                     fg=WARNING_AMBER, bg=BG_DARK)
        self.status_label.pack(side=tk.RIGHT, pady=(5, 0))

    def _create_card(self, parent, title):
        card = tk.Frame(parent, bg=CARD_BG, bd=1, relief=tk.FLAT,
                        highlightbackground=BORDER_COLOR, highlightthickness=1)
        tk.Label(card, text=title, font=("Segoe UI", 12, "bold"),
                 fg=TEXT_LIGHT, bg=CARD_BG, pady=10).pack(fill=tk.X)

        canvas = tk.Canvas(card, bg=CANVAS_BG, width=PREVIEW_W, height=PREVIEW_H, highlightthickness=0)
        canvas.pack(padx=15, pady=5)
        canvas.create_text(PREVIEW_W // 2, PREVIEW_H // 2, text="No Image Selected",
                           fill=TEXT_MUTED, font=("Segoe UI", 10))

        path_lbl = tk.Label(card, text="—", font=("Segoe UI", 8), fg=TEXT_MUTED, bg=CARD_BG)
        path_lbl.pack()

        btn = tk.Button(card, text="Browse Image", font=("Segoe UI", 10, "bold"),
                        bg=BORDER_COLOR, fg=TEXT_LIGHT, activebackground=ACCENT_BLUE,
                        activeforeground=TEXT_LIGHT, bd=0, padx=15, pady=8, cursor="hand2")
        btn.pack(pady=12)
        return card, canvas, btn, path_lbl

    def _build_image_selection_area(self):
        container = tk.Frame(self, bg=BG_DARK)
        container.pack(fill=tk.X, padx=25, pady=10)
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)

        self.card_a, self.canvas_a, btn_a, self.path_lbl_a = self._create_card(
            container, "1. Reference Signature (Genuine)")
        self.card_a.grid(row=0, column=0, padx=(0, 10), sticky="ew")
        btn_a.config(command=lambda: self._browse_image("A"))

        self.card_b, self.canvas_b, btn_b, self.path_lbl_b = self._create_card(
            container, "2. Questioned Signature (To Verify)")
        self.card_b.grid(row=0, column=1, padx=(10, 0), sticky="ew")
        btn_b.config(command=lambda: self._browse_image("B"))

    def _browse_image(self, target):
        file_path = filedialog.askopenfilename(
            title=f"Select Signature Image {target}",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All Files", "*.*")],
        )
        if not file_path:
            return

        try:
            img = Image.open(file_path).convert("RGB")
            img.thumbnail((PREVIEW_W, PREVIEW_H))
            photo = ImageTk.PhotoImage(img)

            canvas = self.canvas_a if target == "A" else self.canvas_b
            canvas.delete("all")
            canvas.create_image(PREVIEW_W // 2, PREVIEW_H // 2, image=photo)
            canvas.image = photo  # keep a reference or Tk garbage-collects it

            label = self.path_lbl_a if target == "A" else self.path_lbl_b
            label.config(text=os.path.basename(file_path))

            if target == "A":
                self.img_a_path = file_path
            else:
                self.img_b_path = file_path
        except Exception as exc:
            messagebox.showerror("Error", f"Could not load image:\n{exc}")

    def _build_action_button(self):
        action_frame = tk.Frame(self, bg=BG_DARK, pady=10)
        action_frame.pack(fill=tk.X, padx=25)

        self.verify_btn = tk.Button(action_frame, text="🔍  Verify Signatures Match",
                                    font=("Segoe UI", 13, "bold"), bg=ACCENT_BLUE, fg=TEXT_LIGHT,
                                    activebackground=ACCENT_HOVER, activeforeground=TEXT_LIGHT,
                                    bd=0, pady=12, cursor="hand2", command=self._on_verify_clicked)
        self.verify_btn.pack(fill=tk.X)
        self.progress = ttk.Progressbar(action_frame, mode="indeterminate", style="TProgressbar")

    def _build_results_area(self):
        self.results_frame = tk.Frame(self, bg=CARD_BG, bd=1, relief=tk.FLAT,
                                      highlightbackground=BORDER_COLOR, highlightthickness=1)
        self.results_frame.pack(fill=tk.BOTH, expand=True, padx=25, pady=(5, 20))

        self.verdict_label = tk.Label(self.results_frame, text="Awaiting Verification...",
                                      font=("Segoe UI", 18, "bold"), fg=TEXT_MUTED, bg=CARD_BG, pady=15)
        self.verdict_label.pack(fill=tk.X)

        metrics = tk.Frame(self.results_frame, bg=CARD_BG)
        metrics.pack(fill=tk.X, padx=20, pady=5)
        metrics.columnconfigure((0, 1, 2, 3), weight=1)

        self.metric_similarity = self._add_metric_box(metrics, 0, "Similarity Score")
        self.metric_confidence = self._add_metric_box(metrics, 1, "Confidence")
        self.metric_distance = self._add_metric_box(metrics, 2, "Euclidean Dist.")
        self.metric_cosine = self._add_metric_box(metrics, 3, "Cosine Sim.")

        cam_frame = tk.Frame(self.results_frame, bg=CARD_BG, pady=10)
        cam_frame.pack(fill=tk.BOTH, expand=True, padx=20)
        tk.Label(cam_frame, text="AI Attention Map (Grad-CAM — reference vs questioned)",
                 font=("Segoe UI", 10, "bold"), fg=TEXT_MUTED, bg=CARD_BG).pack(anchor="w")

        self.cam_label = tk.Label(cam_frame, bg=CANVAS_BG, height=8,
                                  text="Heatmap will appear here after verification",
                                  fg=TEXT_MUTED, font=("Segoe UI", 9))
        self.cam_label.pack(fill=tk.BOTH, expand=True, pady=5)

    def _add_metric_box(self, parent, col, title):
        box = tk.Frame(parent, bg=PANEL_BG, padx=10, pady=10, bd=1, relief=tk.FLAT)
        box.grid(row=0, column=col, padx=5, sticky="ew")
        tk.Label(box, text=title, font=("Segoe UI", 9), fg=TEXT_MUTED, bg=PANEL_BG).pack()
        value = tk.Label(box, text="--", font=("Segoe UI", 14, "bold"), fg=TEXT_LIGHT, bg=PANEL_BG)
        value.pack(pady=(2, 0))
        return value

    # ------------------------------------------------------------- inference

    def _on_verify_clicked(self):
        if not self.model:
            messagebox.showwarning("Please Wait", "Model is still loading...")
            return
        if not self.img_a_path or not self.img_b_path:
            messagebox.showwarning("Missing Input", "Please select BOTH reference and test signature images.")
            return

        self.verify_btn.config(state=tk.DISABLED, bg=BORDER_COLOR)
        self.progress.pack(fill=tk.X, pady=(8, 0))
        self.progress.start(10)
        threading.Thread(target=self._run_inference_thread, daemon=True).start()

    def _run_inference_thread(self):
        try:
            result = predict_pair(self.model, self.img_a_path, self.img_b_path,
                                  self.transform, self.device, threshold=DIST_THRESHOLD)
            cam_image = self._build_cam_image()
            self._post(lambda: self._update_results_ui(result, cam_image))
        except Exception as exc:
            self._post(lambda e=exc: messagebox.showerror("Inference Error", str(e)))
        finally:
            self._post(self._reset_verify_button)

    def _build_cam_image(self):
        """Compute Grad-CAM for THIS pair (rather than reading a stale file from disk)."""
        img_a = Image.open(self.img_a_path).convert("L")
        img_b = Image.open(self.img_b_path).convert("L")
        tensor_a = self.transform(img_a).unsqueeze(0).to(self.device)
        tensor_b = self.transform(img_b).unsqueeze(0).to(self.device)

        cam = self.gradcam.generate(tensor_a, reference_tensor=tensor_b)
        overlay = colorize_cam(cam, img_a)

        original = img_a.convert("RGB").resize(overlay.size)
        combined = Image.new("RGB", (overlay.width * 2 + 12, overlay.height), CANVAS_BG)
        combined.paste(original, (0, 0))
        combined.paste(overlay, (overlay.width + 12, 0))
        combined.thumbnail((900, CAM_H))
        return combined

    def _reset_verify_button(self):
        self.progress.stop()
        self.progress.pack_forget()
        self.verify_btn.config(state=tk.NORMAL, bg=ACCENT_BLUE)

    def _update_results_ui(self, result, cam_image):
        is_match = result["prediction"] == "Genuine Match"
        self.verdict_label.config(
            text="✔  GENUINE MATCH" if is_match else "✖  FORGED / NO MATCH",
            fg=SUCCESS_GREEN if is_match else DANGER_RED,
        )

        self.metric_similarity.config(text=f"{result['similarity_score']:.1f}%")
        self.metric_confidence.config(text=f"{result['confidence']:.1f}%")
        self.metric_distance.config(text=f"{result['euclidean_distance']:.4f}")
        self.metric_cosine.config(text=f"{result['cosine_similarity']:.4f}")

        if cam_image is not None:
            photo = ImageTk.PhotoImage(cam_image)
            self.cam_label.config(image=photo, text="", height=0)
            self.cam_label.image = photo


if __name__ == "__main__":
    DeepSignGUI().mainloop()
