# Integration contract

**For:** Member 4 (model development), with Members 3 and 5 for reference
**From:** Member 6 (application development and integration)
**Course:** BCSC 4178 - Deep Learning | Group 7

This document describes the one thing the application needs from the model, so
that integration takes minutes instead of a rebuild. Nothing else about how the
model is trained affects the application.

---

## 1. Status

Member 4's notebook, `notebooks/member4_model_development.ipynb`, meets this
contract: it saves the model and tokenizer, stores the category names in the
right order, and uses 128 tokens. Its zip is named `ag_news_model.zip`.
The model scored 94.50% accuracy on the 7,600 test articles.

---

## 2. What the application expects

A folder saved by Hugging Face, placed at:

```
models/distilbert-agnews/
```

The application checks for `config.json` plus one weights file, and refuses to
start on that backend if either is missing. A complete folder looks like this:

| File | Written by | Purpose |
|---|---|---|
| `config.json` | `model.save_pretrained()` | Architecture and the category names |
| `model.safetensors` | `model.save_pretrained()` | The fine-tuned weights |
| `tokenizer_config.json` | `tokenizer.save_pretrained()` | Tokenizer settings |
| `vocab.txt` | `tokenizer.save_pretrained()` | Word-piece vocabulary |
| `special_tokens_map.json` | `tokenizer.save_pretrained()` | `[CLS]`, `[SEP]` and friends |

Roughly 260 MB in total.

---

## 3. How the model is saved

Section 5 of Member 4's notebook does this. In short:

```python
trainer.save_model("ag_news_model")
tok.save_pretrained("ag_news_model")
shutil.make_archive("ag_news_model", "zip", "ag_news_model")
```

If the model is re-trained, keep `id2label` in the `from_pretrained` call.
Without it the model reports `LABEL_0` to `LABEL_3` and the application has to
assume the order.

---

## 4. Installing the model into the application

Anyone cloning the repository does this once:

```bash
# from the project root
unzip ag_news_model.zip -d models/distilbert-agnews
streamlit run app/streamlit_app.py
```

No code changes. The application detects the folder on startup and switches
from the placeholder to the real model by itself. The sidebar will change from
an orange placeholder notice to a green one naming our model.

Verify with:

```bash
python tests/test_predictor.py
```

---

## 4b. Also publish it to the Hugging Face Hub

We are deploying the application to Streamlit Community Cloud, which builds from
GitHub and therefore cannot see the `models/` folder. The deployed app downloads
our model from the Hugging Face Hub instead, so the same zip also needs
publishing there, once:

```python
from huggingface_hub import login
login()  # token from huggingface.co/settings/tokens

model.push_to_hub("your-username/distilbert-agnews")
tok.push_to_hub("your-username/distilbert-agnews")
```

Send Member 6 the resulting `username/repo-name`. Full instructions, including
the Community Cloud settings, are in [DEPLOYMENT.md](DEPLOYMENT.md).

---

## 5. Why the model is not in Git

GitHub rejects files over 100 MB, and the weights are about 260 MB. `models/`
is therefore in `.gitignore`. Share the zip through Google Drive or WhatsApp
and keep the link in the repository README.

If we later want it inside the repository, the options are Git LFS or pushing
the model to the Hugging Face Hub and loading it by name. Neither is needed
for this submission.

---

## 6. Handover checklist

Member 4 to confirm:

- [ ] `trainer.save_model()` and `tokenizer.save_pretrained()` have been run
- [ ] `id2label` prints the four category names in the order World, Sports, Business, Sci/Tech
- [ ] The zip contains `config.json` and `model.safetensors`
- [ ] The maximum token length used in training is stated (the notebook uses 128)
- [ ] The zip has been shared with Members 5 and 6
- [ ] Final test accuracy is recorded for the report (94.50%)

Member 6 will confirm in return:

- [ ] The application loads the model and the sidebar reports `finetuned`
- [ ] All four example articles are classified correctly
- [ ] Batch mode runs over Member 3's `ag_news_test_clean.csv`
- [ ] Predictions match Member 5's evaluation on the same sample articles

---

## 7. If the token length changes

`MAX_LENGTH` in `app/config.py` is set to 128 to match the training notebook.
If Member 4 re-trains at a different length, tell Member 6 and that one number
gets changed. Serving a model at a different truncation length than it was
trained at quietly degrades accuracy, and nothing in the interface would show it.
