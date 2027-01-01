# Integration contract

**For:** Member 4 (model development), with Members 3 and 5 for reference
**From:** Member 6 (application development and integration)
**Course:** BCSC 4178 - Deep Learning | Group 7

This document describes the one thing the application needs from the model, so
that integration takes minutes instead of a rebuild. Nothing else about how the
model is trained affects the application.

---

## 1. The problem this fixes

The training notebook fine-tunes DistilBERT and evaluates it, but it never
saves it. There is no `save_pretrained`, no `save_model` and no `torch.save`
anywhere in it. That means:

- the trained weights disappear when the Colab session ends;
- Member 5 cannot re-run the evaluation without re-training;
- Member 6 has nothing to integrate into the application.

Everything below is the fix. It is four lines of code and one upload.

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

## 3. Code to add at the end of the training notebook

Add this as a new cell, immediately after `trainer.train()` and before the
Colab session is closed.

```python
# ---- Save the fine-tuned model for the application (Member 6) ----
SAVE_DIR = "distilbert-agnews"

trainer.save_model(SAVE_DIR)        # writes config.json + model.safetensors
tokenizer.save_pretrained(SAVE_DIR) # writes the tokenizer files

# Confirm the category names travelled with the model. Without these the
# application cannot tell label 0 from label 3 and every prediction is wrong.
from transformers import AutoConfig
print(AutoConfig.from_pretrained(SAVE_DIR).id2label)
# Expected: {0: 'World', 1: 'Sports', 2: 'Business', 3: 'Sci/Tech'}

# Zip it so it downloads as one file instead of five
import shutil
shutil.make_archive("distilbert-agnews", "zip", SAVE_DIR)
print("Ready to download: distilbert-agnews.zip")
```

Then download `distilbert-agnews.zip` from the Colab file browser and share it
with the group.

> The `id2label` check matters. The current training cell already passes
> `id2label` to `from_pretrained`, which is correct. Please keep it. A model
> saved without it reports `LABEL_0` to `LABEL_3`, and the application then has
> to guess the order.

---

## 4. Installing the model into the application

Anyone cloning the repository does this once:

```bash
# from the project root
unzip distilbert-agnews.zip -d models/distilbert-agnews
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
tokenizer.push_to_hub("your-username/distilbert-agnews")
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
- [ ] Final test accuracy is recorded for the report (the current run reports 91.24%)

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
