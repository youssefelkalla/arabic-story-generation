# Member 3 - Streamlit interface
# Run with:  streamlit run app.py

import os
from pathlib import Path

import streamlit as st
import torch
from arabert.preprocess import ArabertPreprocessor
from transformers import AutoModelForCausalLM, AutoTokenizer

# On Colab, MODEL_DIR points to Google Drive. Locally, the model folder sits next to this file
MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "aragpt2_stories_clean"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# 1. Load the model once and keep it in memory between clicks
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR).to(DEVICE)
    model.eval()
    prep = ArabertPreprocessor(model_name="aubmindlab/aragpt2-base")
    return tokenizer, model, prep


# 2. Same generation settings as Member 2's notebook
def generate_story(prompt, max_new_tokens, temperature):
    tokenizer, model, prep = load_model()
    inputs = tokenizer(prep.preprocess(prompt), return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return prep.unpreprocess(text)


# 3. The page
st.set_page_config(page_title="مولّد القصص العربية", page_icon="📖")
st.markdown(
    "<style>.stApp, textarea {direction: rtl; text-align: right;}"
    "[data-testid='stSlider'] {direction: ltr;}</style>",
    unsafe_allow_html=True,
)
st.title("📖 مولّد القصص العربية القصيرة")

if not MODEL_DIR.exists():
    st.error(f"فولدر الموديل غير موجود: {MODEL_DIR.name}")
    st.stop()

prompt = st.text_area("اكتب بداية القصة", "ذات مرة، كانت هناك فتاة صغيرة تحب الرسم.")
max_new_tokens = st.slider("أقصى طول للقصة (tokens)", 50, 400, 250, 50)
temperature = st.slider("درجة الإبداع (temperature)", 0.1, 1.2, 0.5, 0.1)

if st.button("اكتب القصة"):
    if not prompt.strip():
        st.warning("اكتب بداية القصة أولًا.")
    else:
        with st.spinner("جاري كتابة القصة..."):
            story = generate_story(prompt.strip(), max_new_tokens, temperature)
        st.write(story)
