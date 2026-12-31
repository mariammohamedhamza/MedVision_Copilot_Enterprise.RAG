# MedVision Copilot — Multimodal Clinical Triage AI

[Python 3.11](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2F)
[PyTorch](https://www.google.com/search?q=https%3A%2F%2Fpytorch.org%2F)
[timm](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fhuggingface%2Fpytorch-image-models)
[Qdrant](https://www.google.com/search?q=https%3A%2F%2Fqdrant.tech%2F)
[LangGraph](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Flangchain-ai%2Flanggraph)
[FastAPI](https://www.google.com/search?q=https%3A%2F%2Ffastapi.tiangolo.com%2F)
[License: MIT](https://www.google.com/search?q=LICENSE)

An end-to-end **production-style multimodal clinical decision-support prototype** built on the **DermaMNIST** dermoscopy benchmark and clinical dermatology guidelines. It combines **Classical ML, Neural Networks, Deep Learning Vision Backbones, Clinical NLP (`Bio_ClinicalBERT`), Hybrid RAG (Qdrant + BM25 + Cross-Encoder Reranking), PII Guardrails (Presidio), and LangGraph Agentic Orchestration** with strict Pydantic JSON outputs.

> **Medical Disclaimer:** This repository is a **research and portfolio prototype** only. It is **not** a certified medical device and must never be used for autonomous diagnosis or clinical decision-making.

---

## System Architecture

```mermaid
flowchart LR
    A[Patient Note + Dermoscopy Image] --> B[1. Guardrails Node\nPresidio / Regex PII Masking]
    B --> C[2. Vision Node\nConvNeXt / EfficientNet / ResNet / Swin\nReview Threshold >= 0.75]
    C --> D[3. Clinical NER Node\nBio_ClinicalBERT + Lexicon]
    D --> E[4. Hybrid RAG Node\nQdrant Dense + BM25 RRF\n+ Cross-Encoder Reranker]
    E --> F[5. Synthesize Node\nPydantic DiagnosticReport JSON\n+ Langfuse Trace]
    F --> G[FastAPI / Gradio UI]
```

---

## Key Features

- **Unified Vision Benchmark (10 Models across 3 Families):**
  - **Classical ML (51 engineered ABCD/color/texture features):** `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `RBF_SVM`
  - **Neural Network:** `PyTorch TabularMLP` (BatchNorm + GELU + Dropout + CosineAnnealingLR)
  - **Deep Learning (`PyTorch` + `timm`):** Custom `MedCNN`, `resnet50`, `efficientnet_b3`, `convnext_small.fb_in22k_ft_in1k_384`, `swin_tiny_patch4_window7_224`
- **Clinical NLP & Entity Extraction:** `emilyalsentzer/Bio_ClinicalBERT` integration for extracting `symptoms`, `medications`, and `labs` with a deterministic clinical lexicon fallback.
- **Two-Stage Hybrid RAG:** Persistent local **Qdrant** combining `BAAI/bge-small-en-v1.5` dense vectors + `Qdrant/bm25` sparse IDF vectors via **Reciprocal Rank Fusion (RRF)**, followed by `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder reranking.
- **Safety & Privacy Guardrails:** Automated **Microsoft Presidio** PHI/PII anonymization (with regex fallback) tested against an 8-case zero-leakage regression suite, plus mandatory **human-in-the-loop review flags** when vision confidence `< 0.75`.
- **Agentic Workflow & Observability:** 5-node **LangGraph** state machine outputting schema-validated **Pydantic `DiagnosticReport`** objects, tracked with **MLflow** and optional **Langfuse** tracing.
- **Deployment Ready:** Includes both a **FastAPI REST API** (`/health`, `/analyze`), an interactive **Gradio** demo UI, `Dockerfile`, and `docker-compose.yml`.
- **14 Publication-Grade Visualizations:** Class imbalance charts, 7×5 lesion sample gallery, RGB/luminance profiles, 2D PCA projection, augmentation previews, confusion matrices, RF feature importances, learning curves, ROC curves, accuracy-vs-latency bubble plot, RAG score comparison, LangGraph diagram, and a 3-panel evaluation dashboard.

---

## Project Structure

```text
MedVision_Copilot/
├── MedVision_Copilot_Enterprise.ipynb   # End-to-end 72-cell portfolio notebook
├── requirements.txt                     # Python dependencies
├── Dockerfile                           # Container build for FastAPI server
├── docker-compose.yml                   # Local Qdrant + API stack
├── README.md
└── src/
    ├── config.py                        # Centralized frozen dataclass config
    ├── data/
    │   ├── acquire.py                   # DermaMNIST downloader & protocol PDF seeder
    │   ├── eda.py                       # Automated EDA summary module
    │   ├── preprocess_vision.py         # Albumentations, class weights, 51 tabular features
    │   └── preprocess_docs.py           # PyMuPDF chunking with PII masking
    ├── vision/
    │   ├── ml_baselines.py              # 4 classical ML classifiers + MLflow tracking
    │   ├── mlp_model.py                 # PyTorch TabularMLP neural network baseline
    │   └── dl_models.py                 # MedCNN + timm transfer-learning factory
    ├── nlp/
    │   └── clinical_ner.py              # Bio_ClinicalBERT + clinical lexicon NER
    ├── rag/
    │   ├── index_qdrant.py              # Hybrid dense+sparse Qdrant indexer
    │   └── retriever.py                 # RRF fusion + cross-encoder reranker
    ├── guardrails/
    │   └── pii_masker.py                # Presidio + regex PHI/PII anonymizer
    ├── agent/
    │   ├── schemas.py                   # Strict Pydantic DiagnosticReport schemas
    │   ├── tracing.py                   # Safe Langfuse observability wrapper
    │   └── graph.py                     # 5-node LangGraph workflow
    ├── eval/
    │   ├── guardrail_tests.py           # 8-case PII zero-leakage regression suite
    │   ├── rag_eval.py                  # 50-case retrieval benchmark + RAGAS hook
    │   └── observability.py             # Human-in-the-loop run summaries
    ├── api/
    │   └── server.py                    # FastAPI microservice (/health, /analyze)
    └── demo/
        └── app_gradio.py                # Interactive Gradio triage interface
```

---

## Model Selection Guide

| Layer | Recommended Model | Why It Was Selected |
| :--- | :--- | :--- |
| **Primary Vision Model** | `convnext_small.fb_in22k_ft_in1k_384` | Best balance of ImageNet-22k transfer quality, strong local texture inductive bias for dermoscopy, and stable fine-tuning on a single T4 GPU. |
| **Edge / Fast Vision Alternative** | `efficientnet_b3` | High accuracy-per-FLOP when low latency or smaller VRAM footprint matters. |
| **Clinical NLP / NER** | `emilyalsentzer/Bio_ClinicalBERT` | Pretrained directly on MIMIC-III clinical notes, outperforming general-domain BERT on symptoms, medications, and labs. |
| **Dense Retrieval Embeddings** | `BAAI/bge-small-en-v1.5` | Lightweight, fast, and strong semantic recall for medical paraphrases inside Qdrant. |
| **Sparse Lexical Retrieval** | `Qdrant/bm25` | Captures exact clinical terminology, drug names, and diagnostic acronyms that dense vectors can miss. |
| **Reranker** | `Xenova/ms-marco-MiniLM-L-6-v2` | Compact cross-encoder that sharply boosts top-k passage precision after RRF fusion. |

---

## Benchmark Results

> **Run Note:** Execute `MedVision_Copilot_Enterprise.ipynb` on **Google Colab (T4 GPU)** with `RUN_ALL_DL_BACKBONES = True` and copy the auto-generated table from `artifacts/metrics/model_leaderboard.md` below so all published metrics reflect your exact run.

| Model | Family | Macro-F1 | Balanced Acc | Macro AUROC | Params (M) | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *Run notebook on T4 GPU to populate* | — | — | — | — | — | — |

---

## Quickstart

### Option 1: Google Colab (Recommended)
1. Upload `MedVision_Copilot_Enterprise.ipynb` to [Google Colab](https://www.google.com/search?q=https%3A%2F%2Fcolab.research.google.com%2F).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all** (optionally set `LAUNCH_GRADIO = True` in Section 12 for a live preview link).

### Option 2: Local Python
```bash
git clone https://github.com/<your-username>/MedVision-Copilot.git
cd MedVision-Copilot
pip install -r requirements.txt
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

### Option 3: Docker Compose (Qdrant + FastAPI)
```bash
docker compose up --build
```

---

## License

Released under the [MIT License](https://www.google.com/search?q=LICENSE). Dataset credit: **MedMNIST / DermaMNIST** (HAM10000).
