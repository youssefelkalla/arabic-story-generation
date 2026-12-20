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
# Streamlit reruns the whole file on every click, so cache_resource avoids loading the model again
@st.cache_resource
def load_model():
    # the fine-tuned model from Member 2
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR).to(DEVICE)
    model.eval()  # testing mode, no training
    prep = ArabertPreprocessor(model_name="aubmindlab/aragpt2-base")
    return tokenizer, model, prep


# 2. Same generation settings as Member 2's notebook
def generate_story(prompt, max_new_tokens, temperature):
    tokenizer, model, prep = load_model()
    inputs = tokenizer(prep.preprocess(prompt), return_tensors="pt").to(DEVICE)
    with torch.no_grad():  # no training, saves memory
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,  # chosen by the user
            do_sample=True,  # some randomness, so each story is different
            temperature=temperature,  # chosen by the user: higher = more creative, more mistakes
            top_p=0.9,  # only the top words that add up to 90% probability
            repetition_penalty=1.15,  # make already used words less likely
            no_repeat_ngram_size=3,  # never repeat the same 3 tokens in a row
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,  # stop at the end token
        )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)  # numbers back to text
    return prep.unpreprocess(text)


# 3. The page
st.set_page_config(page_title="مولّد القصص العربية", page_icon="📖")
# CSS: write from right to left for Arabic, but keep the sliders left to right
st.markdown(
    "<style>.stApp, textarea {direction: rtl; text-align: right;}"
    "[data-testid='stSlider'] {direction: ltr;}</style>",
    unsafe_allow_html=True,
)
st.title("📖 مولّد القصص العربية القصيرة")

# show an error and stop if the model folder is missing
if not MODEL_DIR.exists():
    st.error(f"فولدر الموديل غير موجود: {MODEL_DIR.name}")
    st.stop()

prompt = st.text_area("اكتب بداية القصة", "ذات مرة، كانت هناك فتاة صغيرة تحب الرسم.")
# slider numbers: minimum, maximum, start value, step
max_new_tokens = st.slider("أقصى طول للقصة (tokens)", 50, 400, 250, 50)
temperature = st.slider("درجة الإبداع (temperature)", 0.1, 1.2, 0.5, 0.1)

if st.button("اكتب القصة"):  # runs only when the button is clicked
    if not prompt.strip():  # empty text box
        st.warning("اكتب بداية القصة أولًا.")
    else:
        with st.spinner("جاري كتابة القصة..."):
            story = generate_story(prompt.strip(), max_new_tokens, temperature)
        st.write(story)
