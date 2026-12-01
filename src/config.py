"""Shared configuration for the News Classifier project.

Both members import their paths and hyperparameters from here, so the
models are trained and compared under the same conditions.
Change a value here (and tell your teammate) rather than in a notebook.
"""
from pathlib import Path

# --- Reproducibility -------------------------------------------------------
SEED = 42

# --- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_TRAIN_PATH = DATA_DIR / "train.jsonl"      # AG News train (120,000 articles)
RAW_TEST_PATH = DATA_DIR / "test.jsonl"        # AG News test (7,600 articles)
PROCESSED_DIR = DATA_DIR / "processed"         # padded sequences, labels, embedding matrices

MODELS_DIR = ROOT_DIR / "models"               # trained .keras models + Word2Vec models
FINAL_MODEL_DIR = MODELS_DIR / "final"         # model deployed in Streamlit

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"          # EDA plots, learning curves, confusion matrices
HISTORIES_DIR = REPORTS_DIR / "histories"      # training histories (JSON)
RESULTS_PATH = REPORTS_DIR / "results.csv"     # one row per evaluated model

TOKENIZER_PATH = PROCESSED_DIR / "tokenizer.json"
LABELS_PATH = PROCESSED_DIR / "labels.json"

# --- Classes ---------------------------------------------------------------
CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]   # index = label id
NUM_CLASSES = len(CLASS_NAMES)

# --- Data split ------------------------------------------------------------
VALIDATION_SIZE = 0.10    # share of the train set kept for validation (stratified)

# --- Text / sequences (provisional: update after the EDA and tokenizer analysis)
VOCAB_SIZE = 20_000       # Tokenizer num_words — set from vocabulary coverage (Partie 2)
MAX_LENGTH = 60           # padding length in tokens — set from length percentiles (Partie 1)
OOV_TOKEN = "<OOV>"
PADDING = "post"
TRUNCATING = "post"

# --- Embeddings ------------------------------------------------------------
# EMBEDDING_DIM must equal W2V_VECTOR_SIZE so Keras and Word2Vec embeddings
# are compared fairly.
EMBEDDING_DIM = 100

W2V_VECTOR_SIZE = EMBEDDING_DIM
W2V_WINDOW = 5
W2V_MIN_COUNT = 2
W2V_EPOCHS = 10
W2V_WORKERS = 4

# --- Models & training -----------------------------------------------------
RNN_UNITS = 64
DROPOUT = 0.3
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
EPOCHS = 15               # upper bound; EarlyStopping usually stops earlier
EARLY_STOPPING_PATIENCE = 2


def ensure_dirs() -> None:
    """Create every output folder used by the project (safe to call often)."""
    for d in (PROCESSED_DIR, MODELS_DIR, FINAL_MODEL_DIR, FIGURES_DIR, HISTORIES_DIR):
        d.mkdir(parents=True, exist_ok=True)
