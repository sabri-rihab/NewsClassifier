import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "preproccessed_data"
MODEL_PATH = ROOT / "models" / "final" / "model.keras"


@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_PATH)

    with open(DATA_DIR / "tokenizer.json", encoding = "utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())

    with open(DATA_DIR / "labels.json", encoding = "utf-8") as f:
        id2label = {int(k): v for k, v in json.load(f).items()}

    return model, tokenizer, id2label


def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


st.title("News Classifier")

if not MODEL_PATH.exists():
    st.error(f'Modèle introuvable : {MODEL_PATH}. Exécutez la Partie 5 du notebook pour le sauvegarder.')
    st.stop()

model, tokenizer, id2label = load_artifacts()

uploaded = st.file_uploader("Importer un article (.txt)", type = ["txt"])
text = st.text_area(
    "Ou saisir un article",
    value = uploaded.read().decode("utf-8") if uploaded else "",
    height = 200
)

if st.button("Prédire") and text.strip():
    max_length = model.input_shape[1]
    sequence = tokenizer.texts_to_sequences([clean_text(text)])
    padded = pad_sequences(sequence, maxlen = max_length, padding = "post", truncating = "post")
    probs = model.predict(padded, verbose = 0)[0]

    st.success(f'Catégorie prédite : {id2label[probs.argmax()]} ({probs.max():.2%})')

    probs_df = pd.DataFrame({
        'catégorie': [id2label[i] for i in range(len(probs))],
        'probabilité': probs
    }).set_index("catégorie")

    st.bar_chart(probs_df)
