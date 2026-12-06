# News Classifier

Classify English news articles into **4 categories**: **World**, **Sports**, **Business** and **Sci/Tech**. The project compares recurrent models (SimpleRNN and LSTM) built on two kinds of word embeddings: a Keras `Embedding` layer learned from scratch, and pre-trained **Word2Vec** vectors (CBOW and Skip-Gram). The best model is deployed in a **Streamlit** app.

![App prediction](docs/images/app_prediction_text.png)

---

## Table of contents

1. [Results at a glance](#results-at-a-glance)
2. [Project structure](#project-structure)
3. [Dataset](#dataset)
4. [Pipeline](#pipeline)
5. [Experiments](#experiments)
6. [Evaluation and comparison](#evaluation-and-comparison)
7. [Analysis](#analysis)
8. [Streamlit app](#streamlit-app)
9. [How to run and test](#how-to-run-and-test)

---

## Results at a glance

| | |
|---|---|
| **Best model** | Word2Vec **Skip-Gram** (frozen) + **LSTM** |
| **Test accuracy** | **92.38 %** |
| **Test macro F1-score** | **0.9238** |
| **Models compared** | 10 |
| **Test set** | 7,600 articles (1,900 per class) |

---

## Project structure

```
News_Classifier/
├── app.py                        # Streamlit app (Part 6)
├── requirements.txt
├── src/
│   └── config.py                 # shared paths and hyperparameters
├── data/
│   ├── train.jsonl               # 120,000 raw articles
│   ├── test.jsonl                # 7,600 raw articles
│   └── preproccessed_data/       # output of preprocessing.ipynb
│       ├── train.csv / val.csv / test.csv
│       ├── sequences.npz         # padded sequences and labels
│       ├── tokenizer.json        # fitted Keras tokenizer (used by the app)
│       └── labels.json           # id -> category name
├── notebook/
│   ├── eda.ipynb                 # exploratory data analysis
│   ├── preprocessing.ipynb       # cleaning, tokenization, padding
│   └── embeding.ipynb            # Keras Embedding, Word2Vec, evaluation, model export
├── models/final/model.keras      # best model (generated, not tracked by git)
└── docs/images/                  # figures and screenshots used in this README
```

---

## Dataset

The dataset is **AG News**: short news articles (title and description) labelled with one of 4 balanced classes.

| Split | Articles |
|---|---|
| Train | 108,000 |
| Validation (10 % of train, stratified) | 12,000 |
| Test | 7,600 |

### Exploratory analysis

The word clouds below come from [eda.ipynb](notebook/eda.ipynb). Each class has clearly different vocabulary (for example *Iraq* and *Prime Minister* for World), which is why a word-based model works well. They also show leftover noise such as `quot`, `lt` and `gt` (HTML entities) and news agency names (`AP`, `Reuters`, `AFP`).

| All articles | World |
|---|---|
| ![Word cloud](docs/images/eda_wordcloud_1.png) | ![World](docs/images/eda_wordcloud_2.png) |
| **Sports** | **Business** |
| ![Sports](docs/images/eda_wordcloud_3.png) | ![Business](docs/images/eda_wordcloud_4.png) |
| **Sci/Tech** | |
| ![Sci/Tech](docs/images/eda_wordcloud_5.png) | |

---

## Pipeline

[preprocessing.ipynb](notebook/preprocessing.ipynb) prepares the data once and saves everything to `data/preproccessed_data/`:

1. **Cleaning**: lowercase, remove URLs, mentions and punctuation, collapse spaces.
2. **Split**: stratified train / validation split (90 / 10, `random_state = 42`).
3. **Tokenization**: Keras `Tokenizer` with a vocabulary of **30,000** words and an `<OOV>` token for unknown words.
4. **Padding**: every sequence is padded or truncated (`post`) to **60** tokens.
5. **Labels**: integer labels `0..3`, used with `sparse_categorical_crossentropy`.

The Streamlit app repeats exactly these steps on new articles, using the saved `tokenizer.json`.

---

## Experiments

All models share the same architecture, so only the embedding and the recurrent layer change:

```
Input(60) -> Embedding(30000, 100) -> SimpleRNN(64) | LSTM(64) -> Dropout(0.3) -> Dense(4, softmax)
```

| Setting | Value |
|---|---|
| Embedding dimension | 100 |
| Recurrent units | 64 |
| Optimizer | Adam |
| Batch size | 128 |
| Max epochs | 15 |
| Early stopping | `val_loss`, patience 5, restores the best weights |

### Experiment 1: Keras Embedding

The embedding weights start random and are learned during supervised training.

| SimpleRNN | LSTM |
|---|---|
| ![](docs/images/curves_keras_simplernn.png) | ![](docs/images/curves_keras_lstm.png) |

### Experiment 2: Word2Vec

Word2Vec is trained with Gensim on the training corpus (`vector_size = 100`, `window = 5`, `min_count = 2`, `epochs = 10`) with both methods: **CBOW** and **Skip-Gram**. The vectors fill an embedding matrix that covers **29,995 of 29,999** words in the vocabulary. This matrix initializes the Keras `Embedding` layer, which is either **frozen** (`trainable = False`) or **fine-tuned** (`trainable = True`).

The Word2Vec vectors learn meaningful neighbours:

| Word | CBOW: nearest words | Skip-Gram: nearest words |
|---|---|---|
| football | basketball, soccer, coaching, hockey | coaching, soccer, coached, basketball |
| oil | crude, kerosene, energy, petrol | crude, prices, petroleum, output |
| microsoft | oracle, intel, windows, linux | msft, windows, microsofts |
| iraq | iraqi, baghdad, afghanistan | iraqi, baghdad, fallujah, iraqis |

Learning curves of the LSTM models:

| | Frozen | Fine-tuned |
|---|---|---|
| **CBOW + LSTM** | ![](docs/images/curves_cbow_lstm_frozen.png) | ![](docs/images/curves_cbow_lstm_finetuned.png) |
| **Skip-Gram + LSTM** | ![](docs/images/curves_skipgram_lstm_frozen.png) | ![](docs/images/curves_skipgram_lstm_finetuned.png) |

Learning curves of the SimpleRNN models:

| | Frozen | Fine-tuned |
|---|---|---|
| **CBOW + SimpleRNN** | ![](docs/images/curves_cbow_simplernn_frozen.png) | ![](docs/images/curves_cbow_simplernn_finetuned.png) |
| **Skip-Gram + SimpleRNN** | ![](docs/images/curves_skipgram_simplernn_frozen.png) | ![](docs/images/curves_skipgram_simplernn_finetuned.png) |

---

## Evaluation and comparison

All 10 models are evaluated on the **same test set** (7,600 articles). Precision, recall and F1 are macro averages, so each of the 4 balanced classes counts equally.

| Rank | Embedding | RNN | Trainable | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 🥇 1 | Skip-Gram | LSTM | No | **0.9238** | **0.9241** | **0.9238** | **0.9238** |
| 2 | Skip-Gram | LSTM | Yes | 0.9182 | 0.9189 | 0.9182 | 0.9181 |
| 3 | CBOW | LSTM | Yes | 0.9159 | 0.9158 | 0.9159 | 0.9159 |
| 4 | CBOW | LSTM | No | 0.9104 | 0.9102 | 0.9104 | 0.9101 |
| 5 | Keras | LSTM | Yes | 0.9100 | 0.9114 | 0.9100 | 0.9100 |
| 6 | Keras | SimpleRNN | Yes | 0.8566 | 0.8576 | 0.8566 | 0.8563 |
| 7 | CBOW | SimpleRNN | No | 0.7230 | 0.7340 | 0.7230 | 0.7202 |
| 8 | CBOW | SimpleRNN | Yes | 0.6888 | 0.7481 | 0.6888 | 0.6662 |
| 9 | Skip-Gram | SimpleRNN | No | 0.5695 | 0.4745 | 0.5695 | 0.5002 |
| 10 | Skip-Gram | SimpleRNN | Yes | 0.3987 | 0.3982 | 0.3987 | 0.3937 |

### Confusion matrices

![Confusion matrices](docs/images/confusion_matrices.png)

### Best model, per class

| Class | Precision | Recall | F1 |
|---|---|---|---|
| World | 0.95 | 0.91 | 0.93 |
| Sports | 0.97 | 0.99 | 0.98 |
| Business | 0.89 | 0.88 | 0.89 |
| Sci/Tech | 0.89 | 0.92 | 0.90 |

---

## Analysis

### Keras Embedding vs Word2Vec

| Embedding | Mean accuracy | Mean F1 |
|---|---|---|
| Keras | 0.8833 | 0.8832 |
| Word2Vec | 0.7560 | 0.7435 |

On average Keras looks better, but the Word2Vec average is pulled down by the unstable SimpleRNN runs. **With an LSTM, all 4 Word2Vec models beat the Keras Embedding** (0.910 to 0.924 accuracy, against 0.910). Word2Vec starts training with vectors that already encode meaning (*oil* is close to *crude* and *petroleum*), so the LSTM converges faster and generalizes better. The Keras Embedding has to learn 3 million weights from the labels alone, and it overfits quickly: train accuracy reaches 0.97 while validation stays around 0.91.

### SimpleRNN vs LSTM

| RNN | Mean accuracy | Mean F1 |
|---|---|---|
| LSTM | 0.9157 | 0.9156 |
| SimpleRNN | 0.6473 | 0.6273 |

**LSTM wins clearly in every setting.** SimpleRNN suffers from vanishing gradients on 60-token sequences: its learning curves oscillate, and with Word2Vec it often gets stuck close to chance level (25 %). The Skip-Gram + SimpleRNN models end at 0.40 and 0.57 accuracy. The gates of the LSTM keep information across the whole sequence, and its training is smooth and stable.

### Impact of fine-tuning the embeddings

| Word2Vec embeddings | Mean accuracy | Mean F1 |
|---|---|---|
| Frozen (`trainable = False`) | 0.7817 | 0.7636 |
| Fine-tuned (`trainable = True`) | 0.7304 | 0.7235 |

For the LSTM models, fine-tuning has only a small effect: **+0.6 points for CBOW, −0.6 points for Skip-Gram**. Fine-tuning adds 3 million trainable weights, so the models fit the training set faster and **overfit earlier**: validation loss starts rising after about 3 epochs. Frozen embeddings act as a regularizer. The frozen Skip-Gram + LSTM kept improving for all 15 epochs and reached the lowest test loss (0.227). For SimpleRNN, fine-tuning makes the already unstable training worse.

### Choice of the best model

**Word2Vec Skip-Gram (frozen) + LSTM** is the model deployed in the app:

- **Best scores** on every metric: 92.38 % accuracy and 0.9238 macro F1.
- **Lowest test loss** (0.227), so its probabilities are also the most reliable.
- **Least overfitting**: the train and validation curves stay close, and validation loss decreases steadily.
- **Lighter to train**: the frozen embedding means only the LSTM and Dense layers are trained.
- **Balanced across classes**: every class has F1 ≥ 0.89. The remaining errors are mostly **Business ↔ Sci/Tech** (for example tech company earnings), which are genuinely close topics.

---

## Streamlit app

[app.py](app.py) loads the saved model, tokenizer and labels, and lets the user:

- **type** an article or **upload** a `.txt` file,
- apply the same **cleaning, tokenization and padding** as in training,
- get the **predicted category** with its confidence,
- see the **probability of each category** in a bar chart.

| Home | Typed article | Uploaded `.txt` |
|---|---|---|
| ![Home](docs/images/app_home.png) | ![Text](docs/images/app_prediction_text.png) | ![Upload](docs/images/app_prediction_upload.png) |

---

## How to run and test

### 1. Install

Python 3.12 is required (see [requirements.txt](requirements.txt)).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### 2. Create the model

The trained model (`models/final/model.keras`, about 75 MB) is **not stored in git**, so it has to be generated once:

1. *(Optional)* Run [preprocessing.ipynb](notebook/preprocessing.ipynb). The preprocessed data is already in `data/preproccessed_data/`.
2. Open [embeding.ipynb](notebook/embeding.ipynb), restart the kernel and click **Run All**. All 10 models are trained, so this takes a while on CPU.
3. The last cell prints:
   ```
   saved : ...\News_Classifier\models\final\model.keras
   ```

### 3. Launch the app

From the project root:

```bash
streamlit run app.py
```

Then open http://localhost:8501.

### 4. Test it

Paste one of these articles, or save it in a `.txt` file and upload it, then click **Prédire**:

| Article | Expected |
|---|---|
| *Manchester United beat Arsenal 2-1 on Sunday after a late goal from their striker, moving the team up to second place in the league table before the Champions League match.* | Sports |
| *Apple unveiled a new version of its software on Tuesday, adding faster processors, improved internet browsing and new security features for computer users and developers.* | Sci/Tech |
| *Oil prices rose to a record high as investors worried about supply, pushing shares of energy companies up on Wall Street.* | Business |
| *Rebels attacked a police station in Baghdad on Monday, killing several officers, as the government prepared for the upcoming elections.* | World |

If the page shows **"Modèle introuvable"**, the model has not been generated yet: go back to step 2.
