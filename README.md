# AG News Classifier — Group 7

Transformer-based news categorisation built for **BCSC 4178 — Deep Learning**.

The application takes a news article and predicts whether it belongs to
**World**, **Sports**, **Business** or **Sci/Tech**, using DistilBERT fine-tuned
on the AG News dataset.

**[Open the live app](https://group7-news-classifier-av7cn2pkiy8dc9wezjsflj.streamlit.app/)** | **[View the model on Hugging Face](https://huggingface.co/stone404x7/distilbert-agnews)**

The app sleeps when nobody is using it, so the first load can take a few minutes.

---

## Quick start

```bash
git clone https://github.com/Elly-su/group7-news-classifier.git
cd group7-news-classifier

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The application opens at `https://group7-news-classifier-av7cn2pkiy8dc9wezjsflj.streamlit.app/`.

To re-run the dataset preparation, training or evaluation notebooks as well,
install `requirements-dev.txt` instead.

**It also runs without the trained model.** With no model installed it falls
back to a placeholder and says so clearly in the sidebar. To use our
model instead, set `HUB_MODEL_ID` before starting the app:

```bash
export HUB_MODEL_ID="stone404x7/distilbert-agnews"
# Windows PowerShell: $env:HUB_MODEL_ID="stone404x7/distilbert-agnews"
```

---

## Results

Member 4's model scored **94.50% accuracy** on all 7,600 AG News test articles
(macro F1 0.9451).

| Category | Precision | Recall | F1-score |
|---|---|---|---|
| World | 0.9671 | 0.9442 | 0.9555 |
| Sports | 0.9858 | 0.9895 | 0.9877 |
| Business | 0.9220 | 0.9079 | 0.9149 |
| Sci/Tech | 0.9065 | 0.9384 | 0.9222 |

It was fine-tuned for 2 epochs on 108,000 articles, with 12,000 more held out
for validation. An earlier model trained on 8,000 articles scored 91.24%; that
figure and its charts, in `member4_5_training_and_evaluation.ipynb`, do not
describe the model used here.

---

## Using a local copy of the model

If you have Member 4's zip, the app can also run without downloading the model:

```bash
unzip ag_news_model.zip -d models/distilbert-agnews
```

Restart the application. The sidebar changes from an orange placeholder notice
to a green one naming our model. See **[docs/INTEGRATION.md](docs/INTEGRATION.md)**
for how the zip is produced and what it must contain.

---

## What the application does

| Tab | Purpose |
|---|---|
| **Classify an article** | Paste one article, get its category, the confidence, and how all four categories scored |
| **Classify a batch** | Paste many lines or upload a CSV, see the predictions as a table, download the results |
| **About** | The four categories, how a prediction is made, and the division of work |

Other behaviour worth knowing:

- **Low-confidence warning.** Below 60% confidence the application says the
  prediction is uncertain and names the runner-up, instead of stating a
  category plainly. Business and Sci/Tech overlap often, and this is where that
  shows up.
- **Truncation notice.** Articles longer than 128 tokens are flagged, because
  only the start is read.
- **Model transparency.** The sidebar always names the model answering, its
  source and its size, so nobody demonstrates a placeholder by accident.

---

## Project structure

```
group7-news-classifier/
├── app/
│   ├── streamlit_app.py     The interface. Knows nothing about transformers.
│   ├── predictor.py         Model loading and prediction. Four backends.
│   └── config.py            Paths, category names, token limit, thresholds.
├── models/                  The trained model goes here (not in Git).
├── notebooks/               Members 3, 4 and 5's work.
├── docs/
│   ├── INTEGRATION.md       The contract between the model and the application.
│   ├── DEPLOYMENT.md        Getting the app onto Streamlit Community Cloud.
│   ├── PUSH_GUIDE.md        Pushing to GitHub and the branch workflow.
│   ├── for_member4_save_cell.py   Ready-to-paste cell that saves the model.
│   └── deliverables/        Members 1, 2 and 6's written work.
├── tests/                   Prediction and interface tests.
├── data/                    Member 3's cleaned CSV files (not in Git).
├── requirements.txt         Runtime only, with CPU-only PyTorch.
├── requirements-dev.txt     Adds the training and evaluation libraries.
└── .streamlit/
    ├── config.toml          Shared theme, so the demo looks the same everywhere.
    └── secrets.toml.example Template for HUB_MODEL_ID (real secrets not in Git).
```

---

## How the pieces fit together

```
Member 3            Member 4              Member 5           Member 6
dataset     ──►     fine-tuned     ──►    evaluation         application
preparation         DistilBERT            metrics            (this repo)
                         │                                        ▲
                         └────────  models/distilbert-agnews/ ────┘
```

The whole handover is one folder. The application reads the category names out
of that folder's `config.json` rather than trusting its own list, so a
different label order is handled correctly, and a model with unexpected category
names is rejected and explained in the sidebar.

### The four backends

| Backend | When it is used | Shown as |
|---|---|---|
| `finetuned` | `models/distilbert-agnews/` exists — the local default | Green — our model |
| `hub` | `HUB_MODEL_ID` is set — how the deployed app gets the model | Green — our model |
| `baseline` | No model of ours available, but internet is | Orange — public stand-in |
| `stub` | Nothing else available | Orange — keyword rule, interface testing only |

Selection is automatic and tried in that order. To force one:

```bash
MODEL_BACKEND=stub streamlit run app/streamlit_app.py
```

The sidebar's **How this model was chosen** panel lists what was tried and why
each option was skipped, which is the first place to look if the application is
not serving the model you expected.

---

## Deployment

The app is live on **[Streamlit Community Cloud](LIVE_LINK)**. Because the 260 MB
model cannot be committed to GitHub, the deployed app downloads it from the
[Hugging Face Hub](https://huggingface.co/stone404x7/distilbert-agnews) instead, using the `hub` backend and a single `HUB_MODEL_ID` secret.

Full instructions: **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**.
Pushing the repo and working on branches: **[docs/PUSH_GUIDE.md](docs/PUSH_GUIDE.md)**.

---

## Testing

```bash
python tests/test_predictor.py     # prediction layer
python tests/test_app.py           # drives the interface itself
pytest tests/                      # if pytest is installed
```

The tests check the contract between model and interface — that every backend
returns all four categories, that the probabilities sum to 1, that batch mode
agrees with single mode, and that awkward input does not crash the interface.
They pass on the placeholder and must keep passing once the real model is in,
which is how we confirm the swap-over worked.

One test is an accuracy gate: once a model is installed it must classify four
obvious sample articles correctly, so a broken or mis-saved model is caught
immediately rather than during the demonstration.

---

## Known limitations

- The model reads only the first 128 tokens of an article, matching how it was
  trained. Long articles are judged on their opening.
- Business and Sci/Tech have the lowest F1-scores (0.9149 and 0.9222).
  Technology company stories can fit both.
- AG News is from 2004, so the model has never seen more recent vocabulary.
- Every article is forced into one of four categories. There is no
  "none of these" option, so sport-adjacent business stories and similar
  borderline cases get a confident-looking answer to a question the model
  cannot really answer.

---

## Division of work

| Member | Responsibility | Deliverable |
|---|---|---|
| 1 | Transformer architecture | `docs/deliverables/member1_transformer_architecture.docx` |
| 2 | Attention mechanisms | `docs/deliverables/member2_attention_mechanisms.docx` |
| 3 | Dataset preparation | `notebooks/member3_dataset_preparation.ipynb` |
| 4 | Model development | `notebooks/member4_model_development.ipynb` |
| 5 | Testing and evaluation | `notebooks/member4_5_training_and_evaluation.ipynb` |
| 6 | Application and integration | `app/`, `tests/`, `docs/deliverables/member6_application_integration.docx` |

---

## Built with

Python, PyTorch, Hugging Face Transformers, Streamlit, pandas, scikit-learn,
matplotlib, and the AG News dataset.
