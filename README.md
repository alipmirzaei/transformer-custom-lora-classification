# Transformer Text Classification and Parameter-Efficient Fine-Tuning with Custom PyTorch LoRA

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/🤗_Transformers-4.30+-yellow.svg)](https://huggingface.co/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A complete implementation of **Low-Rank Adaptation (LoRA)** from scratch in pure PyTorch without external PEFT libraries, evaluated on the **AG News** benchmark (120,000 train, 7,600 test) across 4 balanced topic classes with a specific focus on **Few-Shot Learning** ($K \in [10, 1000]$ samples per class).

By adapting only the Query ($Q$) and Value ($V$) projection weights in all 6 layers of **DistilBERT**, trainable parameters are reduced from **66.95M to 741,124 (1.10%)**, providing over **98.9% memory savings**.

---

## 📑 Academic Reports (English & Persian)

- 📄 **[English Final Report (PDF)](report/report_en.pdf)** — *7 Pages, Publication Standard LaTeX*
- 📄 **[Persian Final Report (PDF)](report/report_fa.pdf)** — *۶ صفحه، استاندارد دانشگاهی با XePersian*

---

## 🧠 Core Contribution: Native Custom LoRA

For any linear projection $h = W_0 x$, the weight update is parameterized via low-rank factorized matrices $A$ and $B$:
$$h = W_0 x + \frac{\alpha}{r} (B \cdot A) x$$
- **Rank:** $r = 8$, **Scaling Factor:** $\alpha = 16$
- **Initialization:** $A \sim \mathcal{U}(-\sqrt{k}, \sqrt{k})$ (Kaiming), $B = 0$ (exact zero initialization ensuring $\Delta W = 0$ at start).

---

## 📊 Experimental Results

### Few-Shot Data Efficiency Sweep (Accuracy on 7,600 Test Samples):

| Sampling Regime ($K$ samples/class) | TF-IDF + Ridge | DistilBERT (Full FT) | **DistilBERT + Custom LoRA** | LoRA Advantage ($\Delta$) |
| :---: | :---: | :---: | :---: | :---: |
| **$K = 10$ (Extreme Few-Shot)** | 56.00\% | 74.87\% | $\mathbf{84.53\%}$ | $\mathbf{+9.66\%}$ |
| **$K = 50$** | 72.64\% | 86.32\% | $\mathbf{87.34\%}$ | $\mathbf{+1.02\%}$ |
| **$K = 100$** | 77.17\% | 86.42\% | $\mathbf{87.22\%}$ | $\mathbf{+0.80\%}$ |
| **$K = 500$** | 83.92\% | 88.50\% | $\mathbf{89.13\%}$ | $\mathbf{+0.63\%}$ |
| **$K = 1000$** | 85.37\% | 89.07\% | $\mathbf{89.51\%}$ | $\mathbf{+0.44\%}$ |

---

## 🚀 Quick Start & Interactive Web Demo

### 1. Installation
```bash
git clone https://github.com/<YOUR_USERNAME>/transformer-custom-lora-classification.git
cd transformer-custom-lora-classification
pip install -r requirements.txt
```

### 2. Run the Interactive Web Application
```bash
python -m uvicorn app.app:app --reload --port 8001
```
Open [http://localhost:8001](http://localhost:8001) to classify real-time news headlines, view confidence distributions across 4 classes, and inspect the 6-stage data-centric cleaning pipeline.

### 3. Open the Research Notebook
```bash
jupyter lab transformer_text_classification.ipynb
```

---

## 📁 Repository Structure

```
├── transformer_text_classification.ipynb   # Complete research & experimentation notebook
├── requirements.txt                       # Python dependencies
├── README.md                              # Project documentation
├── app/                                   # FastAPI interactive application
│   ├── app.py                             # REST API backend
│   ├── lora.py                            # Custom LoRA layer implementation
│   ├── dataset.py                         # Text tokenization & cleaning pipeline
│   ├── models.py                          # PyTorch model definitions
│   ├── results/                           # LoRA weights (.pt) & sweep data (.json)
│   └── web/                               # Frontend UI (HTML5 / Vanilla JS / CSS3)
└── report/                                # Academic report sources and compiled PDFs
    ├── report_en.pdf                      # English academic report
    ├── report_fa.pdf                      # Persian academic report
    ├── report_en.tex                      # English LaTeX source
    ├── report_fa.tex                      # Persian LaTeX source
    └── figures/                           # High-resolution vector/raster plots
```

---

## 👤 Author
- **Ali Mirzaei** (Student ID: 404422172)
- **Course:** Data Mining & Deep Learning — Spring 2026
- **Instructor:** Dr. Hadi Farahani
- **Department:** Computer Science and Engineering, Shahid Beheshti University
