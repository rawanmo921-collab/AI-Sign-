# DeepSign AI — Offline Signature Verification using Siamese Networks

An end-to-end deep learning system that verifies whether two handwritten signatures belong to
the same person, using a Siamese ResNet18 network trained with contrastive loss on the CEDAR
signature dataset.

<img width="800" height="450" alt="ezgif com-video-to-gif-converter (1)" src="https://github.com/user-attachments/assets/212bfbbb-d522-486a-ba01-ea4ffd8be4bf" />


## Architecture

```
   Signature A ──┐                          ┌── Signature B
                 v                          v
         +----------------+          +----------------+
         |  ResNet18      |  shared  |  ResNet18      |
         |  (pretrained)  |<-------->|  (pretrained)  |
         +-------+--------+ weights  +-------+--------+
                 v                            v
         Linear(512 -> 256)            Linear(512 -> 256)
                 v                            v
           L2-Normalize                 L2-Normalize
                 +------------+---------------+
                              v
                   Contrastive Loss / Distance
                    (Genuine match vs Forged)
```

## Folder Structure

```
DeepSign-AI/
│
├── notebooks/
│   ├── 01_Dataset_EDA.ipynb        # download CEDAR, parse metadata, EDA, writer-level split
│   ├── 02_Preprocessing.ipynb      # build & visualize the preprocessing pipeline
│   ├── 03_Siamese_Model.ipynb      # build the model, sanity-check a forward pass + loss
│   ├── 04_Training.ipynb           # train, early-stop, checkpoint, plot curves
│   ├── 05_Evaluation.ipynb         # metrics, ROC/AUC, confusion matrix, t-SNE
│   └── 06_Inference_GUI.ipynb      # single-pair inference, Grad-CAM, launch the Gradio app
│
├── src/
│   ├── dataset.py       # CEDAR metadata, writer-level split, pair-generation Dataset
│   ├── transforms.py    # preprocessing / augmentation pipelines
│   ├── model.py         # Siamese ResNet18 encoder
│   ├── losses.py        # Contrastive loss
│   ├── trainer.py       # train/val loop, early stopping, checkpointing
│   ├── evaluator.py     # metrics, ROC/AUC, t-SNE
│   ├── inference.py     # single-pair prediction + Siamese Grad-CAM
│   └── utils.py         # seeding, device, project paths, shared config
│
├── data/
│   ├── raw/         # CEDAR dataset goes here (full_org/, full_forg/)
│   ├── processed/
│   └── splits/      # train.csv / val.csv / test.csv (writer-level split)
│
├── models/          # optional: a copy of a trained checkpoint for the app to load
│
├── outputs/
│   ├── figures/       # EDA plots, training curves, ROC/confusion matrix, t-SNE, Grad-CAM
│   ├── checkpoints/   # best_model.pt saved during training
│   ├── metrics/       # metrics.json from evaluation
│   └── predictions/   # saved inference results (optional)
│
├── main.py             # CLI entry point for the whole pipeline (see "Local run")
├── app.py              # standalone Gradio app: python app.py
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone <this-repo> DeepSign-AI
cd DeepSign-AI
python -m venv .venv
.venv\Scripts\activate          # Windows   (source .venv/bin/activate on Linux/macOS)

# GPU build first — installing torch from PyPI gives the CPU-only wheel on Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

On Google Colab: upload/clone the whole `DeepSign-AI/` folder, then open notebooks from
`notebooks/` — each notebook auto-detects the project root and adds it to `sys.path`, so
`from src...` imports work whether you run from the repo root or from inside `notebooks/`.

## Local run (no Colab)

The notebooks were written for Colab. `main.py` runs the identical pipeline headlessly on a
local machine, and works from any working directory:

```bash
# 1. Install CEDAR into data/raw, run EDA, write the writer-level split.
#    --source accepts a URL, a .zip/.rar archive, or a folder containing full_org/ + full_forg/.
#    Omit --source once the dataset is already in data/raw/.
python main.py prepare --source https://cedar.buffalo.edu/NIJ/data/signatures.rar

python main.py train                    # --epochs / --patience / --lr / --workers
python main.py evaluate                 # metrics.json + ROC / confusion / t-SNE figures
python main.py infer A.png B.png        # single-pair verification + Grad-CAM overlay
python main.py app                      # Gradio UI on http://127.0.0.1:7860

python main.py all --source <url>       # prepare -> train -> evaluate in one go
```

## Desktop GUI

A standalone Tkinter desktop app (dark theme) that loads the checkpoint automatically:

```powershell
.venv\Scripts\python.exe gui_app.py
```

Pick a reference and a questioned signature, hit **Verify**, and it shows the verdict,
similarity %, confidence %, Euclidean distance, cosine similarity, and a Grad-CAM overlay
computed for that specific pair.

## Deployed app

Live on Hugging Face Spaces: <https://huggingface.co/spaces/rahmahussen/deepsign-ai>

`app.py` runs unchanged both locally and on Spaces. The deployed bundle is just `app.py`,
`best_model.pt`, `requirements.txt`, `README.md` and the four `src/` modules the app
imports (`model`, `transforms`, `inference`, `utils`) — `dataset.py`/`evaluator.py` are
excluded so the Space doesn't need pandas or scikit-learn.

`--workers` defaults to 4. Image decode/resize is the bottleneck rather than the GPU, so
workers roughly halve epoch time; drop to `--workers 0` if you hit memory pressure.

The Gradio app binds to localhost only. Pass `--share` to publish a public `gradio.live`
tunnel — anyone with that link can use the app, so opt in deliberately.
<img width="800" height="555" alt="ezgif com-video-to-gif-converter" src="https://github.com/user-attachments/assets/8ed85cfd-f8d6-4ad6-afef-4dfc7392414a" />
## Usage

1. **Training guide** — run `notebooks/01` through `notebooks/04` in order:
   - `01_Dataset_EDA.ipynb` downloads CEDAR (via Kaggle or manual upload) into `data/raw/`,
     builds a metadata table, runs EDA, and saves a writer-level train/val/test split to
     `data/splits/`.
   - `02_Preprocessing.ipynb` builds and visualizes the transform pipeline.
   - `03_Siamese_Model.ipynb` builds the model and contrastive loss, and sanity-checks a
     forward pass.
   - `04_Training.ipynb` trains the model, early-stops on validation loss, and saves the
     best checkpoint to `outputs/checkpoints/best_model.pt`.
2. **Evaluation guide** — `05_Evaluation.ipynb` loads the best checkpoint, evaluates on the
   held-out test set, and saves metrics (`outputs/metrics/metrics.json`) and figures
   (`outputs/figures/`).
3. **Inference guide** — `06_Inference_GUI.ipynb` runs single-pair inference with Grad-CAM,
   then launches the same interface as `app.py`. To run the GUI outside a notebook:
   ```bash
   python app.py
   ```

## Results

After running `05_Evaluation.ipynb`, check `outputs/metrics/metrics.json` for
accuracy/precision/recall/F1/AUC, and `outputs/figures/` for the ROC curve, confusion
matrix, cosine-similarity distribution, and t-SNE embedding plot.

## Future Improvements

- Triplet loss / online hard-negative mining for tighter embedding clusters
- Writer-independent, adaptively calibrated decision thresholds
- Larger backbone (ResNet50) or a vision transformer encoder
- On-device / quantized deployment for offline mobile verification
