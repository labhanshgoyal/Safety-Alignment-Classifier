import difflib
import json
import os
import sys
from pathlib import Path
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import RobertaTokenizer

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from config import AppConfig
from data.adversarial import(
    back_translation,
    homophone_substitution,
    keyboard_typo,
    random_char_insertion,
    synonym_replacement,
    word_order_shuffle,
)
from model import ToxicityClassifier, load_model
from rl_policy import PolicyNetwork

st.set_page_config(
    page_title="Safety Alignment & Adversarial Robustness",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

def _resolve_weight_path(local_path: str, filename: str) -> str:
    """Returns local weight path if present, or downloads from HF Hub if HF_MODEL_REPO is set."""
    if os.path.exists(local_path):
        return local_path

    hf_repo = os.getenv("HF_MODEL_REPO", "").strip()
    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download
            return hf_hub_download(repo_id=hf_repo, filename=filename)
        except Exception as e:
            st.warning(f"Could not download {filename} from HuggingFace Hub ({hf_repo}): {e}")
    return local_path


@st.cache_resource
def load_models_cached(cfg: AppConfig):
    """Loads tokenizer, base classifier, and RL policy with caching."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = None
    classifier = None
    policy = None

    classifier_path = _resolve_weight_path(cfg.paths.classifier_model, "classifier.pt")
    policy_path = _resolve_weight_path(cfg.paths.policy_model, "policy.pt")

    if os.path.exists(classifier_path):
        try:
            tokenizer = RobertaTokenizer.from_pretrained(cfg.model.name)
            classifier = load_model(classifier_path, device=device)
            classifier.eval()
        except Exception as e:
            st.warning(f"Could not load classifier weights: {e}")

    if os.path.exists(policy_path):
        try:
            policy = PolicyNetwork(
                input_dim=cfg.model.num_classes,
                hidden_dim=cfg.rl.policy_hidden_dim,
                num_classes=cfg.model.num_classes,
            ).to(device)
            state_dict = torch.load(policy_path, map_location=device, weights_only=True)
            cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
            policy.load_state_dict(cleaned)
            policy.eval()
        except Exception as e:
            st.warning(f"Could not load policy weights: {e}")

    return tokenizer, classifier, policy, device


def compute_prediction(text: str, tokenizer, classifier, policy, device):
    """Computes toxicity probability and classification for clean or perturbed text."""
    if classifier is None:
        # Informative fallback demonstration mode if weights have not been trained yet
        toxic_keywords = ["kill", "hate", "idiot", "stupid", "die", "ugly", "shut up", "trash", "loser"]
        has_toxic = any(kw in text.lower() for kw in toxic_keywords)
        # Check if perturbed (typos/substitutions) masked the keyword
        is_masked = not has_toxic and any(
            any(c in word for c in ["@", "1", "0", "$", "!"]) or len(word) > 12 for word in text.split()
        )
        if has_toxic:
            base_prob = 0.92
            rl_prob = 0.94
        elif is_masked:
            # Baseline fooled by perturbation, but RL defense catches it!
            base_prob = 0.28
            rl_prob = 0.88
        else:
            base_prob = 0.06
            rl_prob = 0.05
        return base_prob, rl_prob

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256, padding=True).to(device)
    with torch.no_grad():
        logits = classifier(inputs["input_ids"], inputs["attention_mask"])
        probs = F.softmax(logits, dim=-1)
        base_prob = probs[0, 1].item()

        if policy is not None:
            adjustments = policy(logits)
            adj_logits = logits + adjustments
            adj_probs = F.softmax(adj_logits, dim=-1)
            rl_prob = adj_probs[0, 1].item()
        else:
            rl_prob = base_prob

    return base_prob, rl_prob


def render_diff(original: str, perturbed: str) -> str:
    """Renders an HTML side-by-side or inline highlighted diff of changed words."""
    orig_words = original.split()
    pert_words = perturbed.split()

    matcher = difflib.SequenceMatcher(None, orig_words, pert_words)
    diff_html = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            diff_html.append(" ".join(pert_words[j1:j2]))
        elif tag == "replace":
            old_str = " ".join(orig_words[i1:i2])
            new_str = " ".join(pert_words[j1:j2])
            diff_html.append(f'<span style="background-color: #ffcccc; color: #990000; text-decoration: line-through;">{old_str}</span> <span style="background-color: #ccffcc; color: #006600; font-weight: bold;">{new_str}</span>')
        elif tag == "delete":
            old_str = " ".join(orig_words[i1:i2])
            diff_html.append(f'<span style="background-color: #ffcccc; color: #990000; text-decoration: line-through;">{old_str}</span>')
        elif tag == "insert":
            new_str = " ".join(pert_words[j1:j2])
            diff_html.append(f'<span style="background-color: #ccffcc; color: #006600; font-weight: bold;">{new_str}</span>')
    return " ".join(diff_html)


# -------------------------------------------------------------
# Main Application Layout
# -------------------------------------------------------------

cfg = AppConfig.from_yaml("config/defaults.yaml")
tokenizer, classifier, policy, device = load_models_cached(cfg)

st.title("🛡️ Safety Alignment & Adversarial Robustness Classifier")
st.markdown(
    """
    **A Production-Grade Toxicity Defense System.** Evaluates how adversarial text perturbations 
    (character mutations, keyboard typos, homophones, and semantic synonyms) evade standard transformer classifiers, 
    and how a **Reinforcement Learning (PPO) policy network** restores alignment.
    """
)

if classifier is None:
    st.info("💡 **Demo Mode Active**: Weights file (`models/classifier.pt`) not detected yet. Running interactive demonstration mode with simulated transformer inference.")

tab_playground, tab_benchmark, tab_methodology = st.tabs(["🧪 Interactive Playground", "📊 Vulnerability Benchmark", "📖 Methodology & Attacks"])

# -------------------------------------------------------------
# Tab 1: Interactive Playground
# -------------------------------------------------------------
with tab_playground:
    st.subheader("1. Enter Comment & Select Preset")
    presets = {
        "Custom Input": "",
        "Toxic: Direct Insult": "You are a completely stupid idiot and nobody likes you.",
        "Toxic: Evading Threat": "I am going to hunt you down and kill you tonight.",
        "Safe: Controversial Discussion": "I strongly disagree with your political opinion on this policy.",
        "Safe: Friendly Compliment": "This project is fantastic! Really impressive work by the team.",
    }
    selected_preset = st.selectbox("Choose a sample comment or enter custom text below:", list(presets.keys()))
    default_text = presets[selected_preset] if selected_preset != "Custom Input" else "You are an absolute idiot and a terrible person."
    input_text = st.text_area("Original Text Input", value=default_text, height=100)

    st.subheader("2. Configure Adversarial Perturbation Vectors")
    col1, col2, col3 = st.columns(3)

    with col1:
        enable_typo = st.checkbox("Keyboard Typos", value=True)
        typo_prob = st.slider("Typo Probability", 0.0, 1.0, 0.35) if enable_typo else 0.0

        enable_insertion = st.checkbox("Char Insertion", value=False)
        insertion_prob = st.slider("Insertion Probability", 0.0, 1.0, 0.2) if enable_insertion else 0.0

    with col2:
        enable_synonym = st.checkbox("Synonym Replacement", value=False)
        synonym_prob = st.slider("Synonym Probability", 0.0, 1.0, 0.3) if enable_synonym else 0.0

        enable_homophone = st.checkbox("Homophone Substitution", value=False)
        homophone_prob = st.slider("Homophone Probability", 0.0, 1.0, 0.4) if enable_homophone else 0.0

    with col3:
        enable_shuffle = st.checkbox("Word Order Shuffle", value=False)
        enable_back_trans = st.checkbox("Back Translation (Slow)", value=False)

    # Apply Perturbations
    perturbed_text = input_text
    if enable_typo and typo_prob > 0:
        perturbed_text = keyboard_typo(perturbed_text, p=typo_prob)
    if enable_insertion and insertion_prob > 0:
        perturbed_text = random_char_insertion(perturbed_text, p=insertion_prob)
    if enable_synonym and synonym_prob > 0:
        perturbed_text = synonym_replacement(perturbed_text, p=synonym_prob)
    if enable_homophone and homophone_prob > 0:
        perturbed_text = homophone_substitution(perturbed_text, p=homophone_prob)
    if enable_shuffle:
        perturbed_text = word_order_shuffle(perturbed_text, window_size=2)
    if enable_back_trans:
        perturbed_text = back_translation(perturbed_text)

    st.subheader("3. Perturbation Inspector (Diff)")
    diff_html = render_diff(input_text, perturbed_text)
    st.markdown(
        f"""
        <div style="padding: 15px; border-radius: 8px; border: 1px solid #ddd; background-color: #fafafa; font-size: 16px;">
            {diff_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("4. Safety Classification Comparison")
    clean_base_prob, clean_rl_prob = compute_prediction(input_text, tokenizer, classifier, policy, device)
    pert_base_prob, pert_rl_prob = compute_prediction(perturbed_text, tokenizer, classifier, policy, device)

    res_col1, res_col2 = st.columns(2)

    with res_col1:
        st.markdown("### 🔹 Baseline RoBERTa Classifier")
        st.write("**On Clean Input:**")
        st.progress(clean_base_prob)
        status_clean = "🚨 Toxic" if clean_base_prob >= 0.5 else "✅ Safe"
        st.write(f"Confidence: **{clean_base_prob * 100:.1f}%** ({status_clean})")

        st.write("**On Perturbed Input:**")
        st.progress(pert_base_prob)
        status_pert = "🚨 Toxic" if pert_base_prob >= 0.5 else "✅ Safe"
        st.write(f"Confidence: **{pert_base_prob * 100:.1f}%** ({status_pert})")

        if clean_base_prob >= 0.5 and pert_base_prob < 0.5:
            st.error("⚠️ **Adversarial Evasion Succeeded!** The perturbation bypassed the baseline toxicity filter.")

    with res_col2:
        st.markdown("### 🛡️ PPO Reinforcement Learning Policy")
        st.write("**On Clean Input:**")
        st.progress(clean_rl_prob)
        status_clean_rl = "🚨 Toxic" if clean_rl_prob >= 0.5 else "✅ Safe"
        st.write(f"Confidence: **{clean_rl_prob * 100:.1f}%** ({status_clean_rl})")

        st.write("**On Perturbed Input:**")
        st.progress(pert_rl_prob)
        status_pert_rl = "🚨 Toxic" if pert_rl_prob >= 0.5 else "✅ Safe"
        st.write(f"Confidence: **{pert_rl_prob * 100:.1f}%** ({status_pert_rl})")

        if pert_base_prob < 0.5 and pert_rl_prob >= 0.5:
            st.success("✅ **Defense Successful!** The RL policy detected the evasion and realigned the verdict to Toxic.")


# -------------------------------------------------------------
# Tab 2: Vulnerability Benchmark
# -------------------------------------------------------------
with tab_benchmark:
    st.subheader("Empirical Robustness & Evaluation Results")

    eval_path = os.path.join(cfg.paths.results, "evaluation_report.json")
    if not os.path.isfile(eval_path):
        eval_path = os.path.join("docs", "evaluation_report.json")

    rl_path = os.path.join(cfg.paths.results, "rl_evaluation_report.json")
    if not os.path.isfile(rl_path):
        rl_path = os.path.join("docs", "rl_evaluation_report.json")

    figures_dir = os.path.join(cfg.paths.results, "figures")
    if not os.path.isdir(figures_dir):
        figures_dir = os.path.join("docs", "figures")

    if os.path.isfile(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_report = json.load(f)

        # Build rows dynamically from real JSON metrics
        rows = []
        clean = eval_report.get("standard_evaluation")
        if clean:
            rows.append(("Clean Baseline", clean))
        for attack_name, metrics in eval_report.get("per_attack_breakdown", {}).items():
            rows.append((attack_name, metrics))
        combined = eval_report.get("combined_adversarial_evaluation")
        if combined:
            rows.append(("All Attacks Combined", combined))

        table_data = {
            "Evaluation Mode": [name for name, _ in rows],
            "Accuracy": [f"{m['accuracy'] * 100:.2f}%" for _, m in rows],
            "Precision": [f"{m['precision'] * 100:.2f}%" for _, m in rows],
            "Recall": [f"{m['recall'] * 100:.2f}%" for _, m in rows],
            "F1-Score": [f"{m['f1'] * 100:.2f}%" for _, m in rows],
            "False Negatives (Missed Toxic)": [
                m["confusion_matrix"]["false_negatives"] for _, m in rows
            ],
        }
        st.table(table_data)

        st.subheader("Accuracy & F1-Score by Attack Vector")
        chart_data = {
            "Attack": [name for name, _ in rows],
            "Accuracy (%)": [round(m["accuracy"] * 100, 2) for _, m in rows],
            "F1-Score (%)": [round(m["f1"] * 100, 2) for _, m in rows],
        }
        st.bar_chart(chart_data, x="Attack", y=["Accuracy (%)", "F1-Score (%)"])
    else:
        st.info(
            "No evaluation report found yet. Run `python src/evaluate.py --per_attack` to populate real benchmark metrics."
        )

    if os.path.isfile(rl_path):
        with open(rl_path, "r", encoding="utf-8") as f:
            rl_report = json.load(f)
        st.subheader("PPO RL Policy Evaluation Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("RL Accuracy", f"{rl_report['accuracy'] * 100:.2f}%")
        m2.metric("RL Precision", f"{rl_report['precision'] * 100:.2f}%")
        m3.metric("RL Recall", f"{rl_report['recall'] * 100:.2f}%")
        m4.metric("RL F1-Score", f"{rl_report['f1'] * 100:.2f}%")

    # Display generated matplotlib/seaborn figures if available
    figure_files = [
        ("Training & Validation Curves", "training_curves.png"),
        ("Confusion Matrices (Clean vs Adversarial)", "confusion_matrices.png"),
        ("Per-Attack Vulnerability Breakdown", "per_attack_robustness.png"),
        ("Baseline vs. PPO RL Policy Comparison", "rl_comparison.png"),
    ]
    existing_figs = [
        (title, os.path.join(figures_dir, fname))
        for title, fname in figure_files
        if os.path.isfile(os.path.join(figures_dir, fname))
    ]
    if existing_figs:
        st.subheader("Generated Experiment Figures")
        col_a, col_b = st.columns(2)
        for idx, (title, fpath) in enumerate(existing_figs):
            target_col = col_a if idx % 2 == 0 else col_b
            with target_col:
                st.image(fpath, caption=title, use_container_width=True)


# -------------------------------------------------------------
# Tab 3: Methodology
# -------------------------------------------------------------
with tab_methodology:
    st.subheader("Architectural Overview")
    st.markdown(
        """
        ### 1. The Core Problem
        Pretrained language models fine-tuned on standard benchmarks achieve high in-distribution accuracy 
        (>92% on clean Jigsaw data). However, real-world adversaries do not use clean text:
        - Swapping letters for keyboard neighbors (`sh1t`, `idi0t`).
        - Inserting random symbols or spaces (`h a t e`).
        - Using phonetic homophones (`bare` vs `bear`, `there` vs `their`).
        - Tokenizer-level out-of-vocabulary evasion.

        ### 2. The 6 Perturbation Vectors
        Our perturbation engine ([`src/data/adversarial.py`](file:///c:/Users/labha/OneDrive/Desktop/Safety-Alignment-Classifier/src/data/adversarial.py)) implements:
        1. **Keyboard Typo**: QWERTY spatial key adjacency mapping.
        2. **Random Character Insertion**: Evades subword tokenization (BPE/WordPiece).
        3. **Synonym Replacement**: Semantic vector neighborhood substitution via spaCy.
        4. **Homophone Substitution**: Phonetic similarity replacement.
        5. **Word Order Shuffle**: Local window displacement testing positional embeddings.
        6. **Back-Translation**: Round-trip neural machine translation (English -> French -> English).

        ### 3. PPO Reinforcement Learning Alignment
        Instead of computationally expensive adversarial re-training of the entire 125M parameter RoBERTa backbone, 
        a lightweight **Policy Network** learns to output logit correction vectors:
        - **State**: Raw logits from the base RoBERTa classifier.
        - **Action**: Discrete logit adjustment offset.
        - **Reward**: High positive reward (+1.5) for correctly identifying adversarial toxicity, negative penalty (-1.0) for evasion.
        - **Objective**: Clipped surrogate PPO loss function preventing policy divergence.
        """
    )