import streamlit as st
import os
import wandb

from src.inference import DebertaPredictor

st.set_page_config(
    page_title="Smart MCQ Solver",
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
    .runner-up { font-size: 14px; opacity: 0.8; margin-top: 8px; }
</style>
""", unsafe_allow_html=True)

st.title("Smart MCQ Solver")
st.markdown("Fine-tuned **DeBERTa-v3-base** for multiple-choice question answering. Model weights are downloaded from Weights & Biases on first boot.")


@st.cache_resource(show_spinner=False)
def load_model():
    model_path = "models/best_model"

    if not os.path.exists(os.path.join(model_path, "model.safetensors")) and \
       not os.path.exists(os.path.join(model_path, "pytorch_model.bin")):
        st.info("Downloading DeBERTa v5 from Weights & Biases (approx 500MB)... This only happens once.")
        try:
            api = wandb.Api()
            artifact = api.artifact("iitm-genaiProject/23f3001584-t22026/best-model-files:v5")
            artifact.download(root=model_path)
        except Exception as e:
            st.error(f"Download failed. Ensure WANDB_API_KEY is set. Error: {e}")
            return None

    st.info("Loading DeBERTa model into memory...")
    return DebertaPredictor(model_path=model_path)


with st.spinner("Loading DeBERTa v5..."):
    predictor = load_model()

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
        st.error("Model failed to load. Check your WANDB_API_KEY.")
    elif not prompt or not opt_a or not opt_b:
        st.warning("Please enter a question and at least two options.")
    else:
        with st.spinner("Running DeBERTa inference..."):
            options = [opt_a, opt_b, opt_c, opt_d, opt_e]
            options = [o if o else "" for o in options]
            top3 = predictor.predict(prompt, options)

            st.markdown(f"""
            <div class="prediction-box">
                <p style="margin:0; font-size:14px; opacity:0.8;">DEBERTA v5 PREDICTION</p>
                <p class="prediction-text">Top Answer: Option {top3[0]}</p>
                <p class="runner-up">Runner-ups: Option {top3[1]}, Option {top3[2]}</p>
            </div>
            """, unsafe_allow_html=True)

            st.success("Inference complete.")
