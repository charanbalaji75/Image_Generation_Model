# Synthetic Facial Expression Generator — ExpID-Diff

A custom image-conditioned latent diffusion model that generates all 7 FER expression variants from a single source face photo. Built as a clean research pipeline for facial expression dataset augmentation.

---

## Architecture Overview

```
ONE SOURCE FACE
      │
 Source Encoder (CNN + ArcFace projection)
      │
 Identity Features [B, 320, 32, 32]
      │
      ├── happy ──┐
      ├── sad     │  Expression Embedding [B, 256]
      ├── angry   │       │
      ├── fear    │  Conditioning Module
      ├── disgust │  (fuses identity + expression)
      ├── surprise│       │
      └── neutral ┘  Spatial Cond [B, 320, 32, 32]
                         │
                   DDIM Sampling (50 steps)
                   Denoising UNet (latent space)
                         │
                   Autoencoder Decoder
                         │
                7 Expression Images [256×256 → 1024×1024]
```

---

## Project Structure

```
synthetic-expr-gen/
├── models/
│   ├── expid_diff/           ← Custom latent diffusion model
│   │   ├── autoencoder.py    ← Convolutional encoder-decoder (256→32→256)
│   │   ├── source_encoder.py ← Identity feature extractor (CNN + ArcFace)
│   │   ├── expression_embedding.py ← 7-class learned expression embeddings
│   │   ├── conditioning.py   ← Fuses identity + expression features
│   │   ├── unet.py           ← Conditional denoising UNet (latent space)
│   │   ├── diffusion.py      ← DDPM/DDIM forward & reverse diffusion
│   │   └── model.py          ← ExpIDDiff orchestrator class
│   ├── checkpoints/
│   │   ├── autoencoder/      ← autoencoder_best.pt saved here
│   │   └── diffusion/        ← unet_best.pt saved here
│   │   expid_diff_best.pt    ← Combined full model checkpoint
│   ├── face_detector.py      ← InsightFace + MediaPipe landmark detection
│   └── fer_validation.py     ← HuggingFace FER classifier (validation gate)
│
├── training/
│   ├── dataset.py            ← Pairs loader (real dataset or synthetic fallback)
│   ├── losses.py             ← MSE + L1 reconstruction and noise losses
│   ├── train_autoencoder.py  ← Phase 1: Train autoencoder
│   └── train_diffusion.py    ← Phase 2: Train diffusion UNet (AE frozen)
│
├── inference/
│   ├── generate.py           ← Single expression inference helper
│   └── generate_all.py       ← Full batch inference (sequential/micro/full modes)
│
├── api/                      ← FastAPI endpoints (unchanged interface)
├── services/                 ← History and Dataset services
├── utils/                    ← Config, metrics, blending, quality checks
├── legacy_models/            ← Old SD/ControlNet/InstantID/GFPGAN stack (preserved)
└── frontend/                 ← React production build
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download required lightweight models
```bash
python download_models.py
```
This downloads only:
- MediaPipe face landmarker (~3.6 MB)  
- FER classifier `dima806/facial_emotions_image_detection` (~90 MB via HuggingFace cache)

No Stable Diffusion, no ControlNet, no GFPGAN, no IP-Adapter required.

### 3. Train the model (Phase 1 — Autoencoder)
```bash
python -m training.train_autoencoder --epochs 50 --batch_size 8
```
Checkpoint saved to: `models/checkpoints/autoencoder/autoencoder_best.pt`

### 4. Train the model (Phase 2 — Diffusion UNet)
```bash
python -m training.train_diffusion --epochs 100 --batch_size 4 \
    --ae_ckpt models/checkpoints/autoencoder/autoencoder_best.pt
```
Best combined checkpoint saved to: `models/checkpoints/expid_diff_best.pt`

> **Dataset note**: If no real `dataset/personXXX/` folders exist, the training pipeline uses a built-in synthetic face fallback to let you verify the full training loop without any dataset.

### 5. Run the server
```bash
python main.py
```
Or:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

API available at `http://localhost:8000`. Docs at `http://localhost:8000/docs`.

---

## VRAM Batch Mode

Control inference VRAM usage with environment variables:

| Mode | Command | VRAM |
|------|---------|------|
| Sequential (default) | `VRAM_BATCH_MODE=sequential` | ~2–4 GB |
| Micro-batch | `VRAM_BATCH_MODE=micro MICRO_BATCH_SIZE=2` | ~4–6 GB |
| Full batch (all 7 at once) | `VRAM_BATCH_MODE=full` | ~8–12 GB |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload` | Upload source face image |
| `POST` | `/api/generate` | Generate specific expressions |
| `POST` | `/api/generate-all` | Generate all 7 FER expressions |
| `GET`  | `/api/status/{session_id}` | Check generation progress |
| `WS`   | `/api/ws/{session_id}` | Real-time WebSocket progress |
| `GET`  | `/api/download/{session_id}/zip` | Download dataset ZIP |
| `GET`  | `/api/history` | All session history |
| `GET`  | `/api/stats` | System and dataset statistics |

---

## Training Your Own Model — What to Expect

Before training on real data, the model produces **noise-like images** (randomly initialized weights). After training on a paired facial expression dataset (e.g. RAFDB, AffectNet, or your own collected data), identity-preserving expression generation improves proportionally with dataset size and training duration.

The `training/dataset.py` loader automatically scans `dataset/personXXX/` folders created by the web app's upload-and-generate workflow — so every real face you upload and generate becomes training data for the next model iteration.

---

## Legacy Stack (Stable Diffusion / ControlNet / InstantID / GFPGAN)

The original SD/ControlNet/InstantID/GFPGAN pipeline is preserved in `legacy_models/` and can be used as a quality baseline before the custom model is trained:

```
legacy_models/
├── stable_diffusion.py
├── controlnet.py
├── instantid.py
├── ip_adapter.py
├── face_restoration.py
└── weights/GFPGANv1.4.onnx
```
# Image_Generation_Model
# Image_Generation_Model
# Image_Generation_Model
# Image_Generation_Model
# Portfolio
