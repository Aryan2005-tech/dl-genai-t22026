import streamlit as st
import sys
import os
import wandb
import subprocess

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.inference import EnsemblePredictor

st.set_page_config(
    page_title="GenAI Ensemble QA",
    page_icon="🤖",
    layout="centered"
)

st.markdown("""
<style>
    .main { background-color: #0e1117; color: #fafafa; }
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {
        background-color: #1e2532; color: white;
    }
    h1, h2, h3 { color: #4facfe; }
    .prediction-box {
        padding: 20px; border-radius: 10px;
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white; text-align: center; margin-top: 20px;
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.4);
    }
    .prediction-text { font-size: 24px; font-weight: bold; margin: 0; }
</style>
""", unsafe_allow_html=True)

st.title("GenAI QA Ensemble")
st.markdown("Weighted Rank Fusion Ensemble combining **BiLSTM**, **DeBERTa-v3**, and **Qwen-RAG** for multiple-choice question answering.")


@st.cache_resource(show_spinner=False)
def setup_and_load_models():
    os.makedirs("models", exist_ok=True)

    if not os.path.exists("models/best_model/model.safetensors") and not os.path.exists("models/best_model/pytorch_model.bin"):
        st.info("Downloading DeBERTa v5 from Weights & Biases...")
        try:
            api = wandb.Api()
            artifact = api.artifact("iitm-genaiProject/23f3001584-t22026/best-model-files:v5")
            artifact.download(root="models/best_model")
        except Exception as e:
            st.error(f"W&B download failed. Ensure WANDB_API_KEY is set. Error: {e}")
            return None

    if not os.path.exists("models/bilstm/bilstm_best.pt"):
        st.info("Downloading BiLSTM from Weights & Biases...")
        try:
            api = wandb.Api()
            artifact = api.artifact("iitm-genaiProject/23f3001584-t22026/bilstm-model:latest")
            artifact.download(root="models/bilstm")
        except Exception as e:
            st.error(f"BiLSTM download failed. Error: {e}")
            return None

    if not os.path.exists("models/Qwen2.5-0.5B-Instruct"):
        st.info("Downloading Qwen base model from Hugging Face...")
        subprocess.run(["huggingface-cli", "download", "Qwen/Qwen2.5-0.5B-Instruct", "--local-dir", "models/Qwen2.5-0.5B-Instruct"])

    st.info("Loading models into memory...")
    return EnsemblePredictor(model_dir="models/")


with st.spinner("Booting up the Ensemble System..."):
    predictor = setup_and_load_models()

st.markdown("### Question Details")
prompt = st.text_area("Question Prompt", height=100, placeholder="E.g., What is the capital of France?")

col1, col2 = st.columns(2)
with col1:
    opt_a = st.text_input("Option A", placeholder="E.g., London")
    opt_b = st.text_input("Option B", placeholder="E.g., Paris")
    opt_c = st.text_input("Option C", placeholder="E.g., Berlin")
with col2:
    opt_d = st.text_input("Option D", placeholder="E.g., Madrid")
    opt_e = st.text_input("Option E", placeholder="E.g., Rome")

if st.button("Generate Prediction", type="primary", use_container_width=True):
    if predictor is None:
        st.error("Models failed to load. Check your API keys.")
    elif not prompt or not opt_a or not opt_b:
        st.warning("Please enter a question and at least two options.")
    else:
        with st.spinner("Running ensemble inference..."):
            options = [o for o in [opt_a, opt_b, opt_c, opt_d, opt_e] if o]
            best_option = predictor.predict(prompt, options)

            st.markdown(f"""
            <div class="prediction-box">
                <p style="margin:0; font-size:14px; opacity:0.8;">ENSEMBLE PREDICTION</p>
                <p class="prediction-text">Option {best_option}</p>
            </div>
            """, unsafe_allow_html=True)

            st.success("Analysis complete.")
