# 🛡️ Safety Alignment Classifier — Adversarially Robust Toxicity Detection

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?logo=streamlit&logoColor=white)](https://safety-alignment-classifier.streamlit.app/)

An end-to-end NLP safety classification system combining a **fine-tuned RoBERTa classifier**, a **6-vector adversarial text perturbation engine**, a **Proximal Policy Optimization (PPO) reinforcement learning policy network**, and an **interactive Streamlit dashboard**.

---

## 📌 Why This Project?

Standard transformer toxicity classifiers achieve strong accuracy on clean benchmark text, yet real-world malicious actors routinely bypass filters using character swaps, keyboard typos, homophones, and synonym substitutions. This repository builds and benchmarks a complete defense pipeline:

1. **Adversarial Fine-Tuning + Mixed Precision (`fp16` AMP)** on balanced Jigsaw Toxic Comment data (`16,000` training samples, best-validation checkpointing).
2. **6-Vector Adversarial Perturbation Engine** with lazy-loaded & cached NLP backbones.
3. **PPO Reinforcement Learning Policy Network** (`PolicyNetwork`) that adjusts classifier logits at inference time to improve robustness on perturbed text.
4. **Interactive Streamlit Dashboard** for real-time perturbation inspection, word-level diffs, and live Baseline vs. PPO predictions (with automatic Demo Mode fallback when weights are absent).
5. **Automated Evaluation & Visualization Suite** plus **22 `pytest` unit tests**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Raw Comment Input"] --> B["6-Vector Perturbation Engine<br/>(Typos, Insertions, Synonyms,<br/>Homophones, Shuffle, Back-Translation)"]
    A --> C["Clean Tokenization<br/>(RoBERTa Tokenizer, max_len=256)"]
    B --> D["Adversarial Tokenization"]
    C --> E["RoBERTa ToxicityClassifier<br/>(125M Backbone + Linear Head)"]
    D --> E
    E --> F["Raw Logits<br/>[safe, toxic]"]
    F --> G["PPO PolicyNetwork<br/>(MLP: 2 → 128 → 2)"]
    F --> H["Logit Addition<br/>adjusted = logits + policy(logits)"]
    G --> H
    H --> I["Final Safety Verdict<br/>(Safe / Toxic + Confidence)"]
```

### Training & Defense Pipeline

```mermaid
flowchart TD
    D["Jigsaw CSVs<br/>(train.csv, test.csv, test_labels.csv)"] --> P["Preprocessing & 50/50 Class Balancing<br/>(src/data/preprocessing.py)"]
    P --> T["Classifier Training (AMP fp16 + Best Val Checkpoint)<br/>(src/train.py --adversarial_train)"]
    T --> M["models/classifier.pt"]
    M --> E["Per-Attack Evaluation Suite<br/>(src/evaluate.py --per_attack)"]
    M --> R["PPO RL Policy Tuning<br/>(src/rl_policy.py)"]
    R --> PM["models/policy.pt"]
    E --> V["Visualization Suite<br/>(src/evaluation/visualization.py)"]
    R --> V
    M --> S["Streamlit Live Dashboard<br/>(app/streamlit_app.py)"]
    PM --> S
```

---

## 📊 Experimental Results

All evaluations below were measured on `1,000` class-balanced Jigsaw test comments (`500` safe, `500` toxic), trained with `train_size=16000`, `--adversarial_train --adv_prob 0.25`, `batch_size=16`, and `fp16` AMP on an NVIDIA GeForce RTX 3050 (4 GB VRAM).

### 1. Per-Attack Vulnerability Breakdown (Baseline Adversarially-Trained RoBERTa)

| Evaluation Mode | Accuracy | Precision | Recall | F1-Score | False Negatives (Missed Toxic) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean Baseline** | **89.50%** | 84.35% | 97.00% | **90.23%** | 15 |
| Homophone Substitution (`p=0.4`) | 89.60% | 84.49% | 97.00% | 90.32% | 15 |
| Word Order Shuffle (`w=2`) | 88.80% | 83.33% | 97.00% | 89.65% | 15 |
| Keyboard Typo (`p=0.4`) | 87.10% | 82.60% | 94.00% | 87.93% | 30 |
| Random Char Insertion (`p=0.4`) | 86.10% | 81.61% | 93.20% | 87.02% | 34 |
| Synonym Replacement (`p=0.4`) | 85.60% | 80.80% | 93.40% | 86.64% | 33 |
| **All Attacks Combined (`p=0.4`)** | **84.70%** | 78.96% | 94.60% | **86.08%** | 27 |

### 2. Adversarial Defense: Baseline RoBERTa vs. PPO RL Policy (100% Adversarial Test Set)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline RoBERTa (All Attacks Combined)** | 84.70% | 78.96% | 94.60% | 86.08% |
| **PPO RL Policy (`PolicyNetwork`)** | **85.90%** (+1.20%) | **80.58%** (+1.62%) | **94.60%** | **87.03%** (+0.95%) |

### Generated Experiment Figures

| Training & Validation Curves | Per-Attack Robustness Breakdown |
| :---: | :---: |
| ![Training Curves](docs/figures/training_curves.png) | ![Per-Attack Robustness](docs/figures/per_attack_robustness.png) |

| Clean vs. Adversarial Confusion Matrices | Baseline vs. PPO RL Policy |
| :---: | :---: |
| ![Confusion Matrices](docs/figures/confusion_matrices.png) | ![RL Comparison](docs/figures/rl_comparison.png) |

---

## ⚡ Quickstart

### 1. Environment & Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

### 2. Launch the Interactive Streamlit Dashboard

Try the hosted app live at **[safety-alignment-classifier-hbtxhshtws4qex8kschmt7.streamlit.app](https://safety-alignment-classifier-hbtxhshtws4qex8kschmt7.streamlit.app/)**, or run it locally (uses Demo Mode automatically if trained weights are not present yet, or live PyTorch inference once trained):

```bash
streamlit run app/streamlit_app.py
```

### 3. Download Jigsaw Dataset (Required for Training & Evaluation)

Download the [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data) dataset and place `train.csv`, `test.csv`, and `test_labels.csv` inside `./jigsaw_toxicity_data/`:

```powershell
kaggle competitions download -c jigsaw-toxic-comment-classification-challenge
Expand-Archive jigsaw-toxic-comment-classification-challenge.zip -DestinationPath .\jigsaw_toxicity_data -Force
Expand-Archive .\jigsaw_toxicity_data\train.csv.zip -DestinationPath .\jigsaw_toxicity_data -Force
Expand-Archive .\jigsaw_toxicity_data\test.csv.zip -DestinationPath .\jigsaw_toxicity_data -Force
Expand-Archive .\jigsaw_toxicity_data\test_labels.csv.zip -DestinationPath .\jigsaw_toxicity_data -Force
```

### 4. Run Training, Evaluation, RL Tuning & Plotting

All default hyperparameters and paths live in `config/defaults.yaml` and can be overridden via CLI flags:

```bash
# 1. Fine-tune RoBERTa classifier (with AMP fp16 & adversarial augmentation)
python src/train.py --adversarial_train --adv_prob 0.25

# 2. Evaluate clean baseline, combined attacks, and per-attack breakdown
python src/evaluate.py --per_attack

# 3. Train & evaluate the PPO RL policy network
python src/rl_policy.py

# 4. Generate PNG visualizations in results/figures/
python src/evaluation/visualization.py
```

### 5. Run Unit Tests

```bash
pytest tests/ -v
```

---

## 📁 Project Structure

```text
Safety-Alignment-Classifier/
├── app/
│   └── streamlit_app.py             # Interactive dashboard (Playground, Benchmark, Methodology)
├── config/
│   └── defaults.yaml                # Centralized YAML hyperparameters & paths
├── docs/
│   ├── figures/                     # Tracked experiment charts for documentation
│   ├── evaluation_report.json       # Saved baseline & per-attack benchmark metrics
│   ├── rl_evaluation_report.json    # Saved PPO RL adversarial evaluation metrics
│   ├── DESIGN.md                    # System design documentation
│   ├── FLOW.md                      # Pipeline & inference data flow diagrams
│   ├── IMPLEMENTATION_PLAN.md       # Multi-phase engineering roadmap
│   ├── PRD.md                       # Product requirements document
│   ├── SCHEMA.md                    # Data & model tensor schemas
│   └── TRD.md                       # Technical requirements document
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── adversarial.py           # 6-vector perturbation engine & cached spaCy/MarianMT loaders
│   │   ├── dataset.py               # ToxicityDataset, AdversarialTextDataset & DataLoader factories
│   │   └── preprocessing.py         # Text normalization, label binarization, 50/50 class balancing
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── visualization.py         # Matplotlib/Seaborn experiment figure generator
│   ├── config.py                    # Type-safe AppConfig dataclasses (loads YAML)
│   ├── dataset.py                   # Backwards-compatibility facade for src.data
│   ├── evaluate.py                  # Comprehensive evaluation & per-attack breakdown
│   ├── model.py                     # ToxicityClassifier, DataParallel-safe save_model & load_model
│   ├── rl_policy.py                 # PolicyNetwork & PPOAgent training/evaluation
│   └── train.py                     # AMP fp16 training loop, LR warmup, validation & checkpointing
├── tests/
│   ├── conftest.py                  # Pytest path setup
│   ├── test_adversarial.py          # Perturbation vector unit tests
│   ├── test_config.py               # YAML config & fallback tests
│   ├── test_model.py                # Model forward shape, save/load & DataParallel prefix tests
│   ├── test_preprocessing.py        # Text cleaning, balancing & CSV loader tests
│   └── test_rl.py                   # PolicyNetwork & PPO reward/gradient tests
├── app.py                           # Cloud deployment entrypoint wrapper
└── requirements.txt
```

---

## 📄 License

This project is licensed under the terms of the [LICENSE](LICENSE) file.