# Deploying to Streamlit Community Cloud

**For:** Group 7 | **Owner:** Member 6
**Course:** BCSC 4178 — Deep Learning

This gets the application onto a public URL we can open during the
demonstration, on any machine, without installing anything.

---

## The one problem to solve first

The fine-tuned model is about 260 MB. GitHub rejects files over 100 MB, and
Community Cloud builds the app from the GitHub repository, so **the model
cannot travel with the code**.

The fix is to publish the model on the Hugging Face Hub and have the deployed
application download it on first start. The application already supports this:
the `hub` backend exists for exactly this purpose, and the deployed app needs
no code changes, only one secret.

```
Local machine            GitHub                  Streamlit Cloud
code + models/   ──►     code only        ──►    code + downloads
(260 MB ignored)         (a few hundred KB)      the model from HF Hub
                                                          ▲
Hugging Face Hub ─────────────────────────────────────────┘
(the 260 MB model)
```

---

## Step 1 — Publish the model to the Hugging Face Hub

Someone in the group needs a free account at huggingface.co. Then, in the
training notebook or locally:

```bash
pip install huggingface_hub
```

```python
from huggingface_hub import login
login()  # paste an access token from huggingface.co/settings/tokens

from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = "your-username/distilbert-agnews"   # change to the real username

model = AutoModelForSequenceClassification.from_pretrained("distilbert-agnews")
tokenizer = AutoTokenizer.from_pretrained("distilbert-agnews")

model.push_to_hub(REPO)
tokenizer.push_to_hub(REPO)
print("Published:", f"https://huggingface.co/{REPO}")
```

Leave the repository public. A private one needs a token in the deployed app,
which is extra work for no benefit on a coursework project.

Confirm it worked by loading it from a clean machine:

```python
from transformers import pipeline
print(pipeline("text-classification", model="your-username/distilbert-agnews")(
    "The striker scored twice in the cup final."
))
```

---

## Step 2 — Push the repository to GitHub

See **[PUSH_GUIDE.md](PUSH_GUIDE.md)**. Check before pushing that `models/` is
still ignored:

```bash
git status --short          # models/ must not appear
du -sh .git                 # should be well under 10 MB
```

---

## Step 3 — Create the app on Community Cloud

1. Sign in at **share.streamlit.io** with the GitHub account holding the repo.
2. **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - Repository: `your-username/group7-news-classifier`
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
4. Open **Advanced settings** → **Python version: 3.11**.
   (3.13 occasionally has no prebuilt PyTorch wheel, which fails the build.)
5. Still in Advanced settings, paste into **Secrets**:

```toml
HUB_MODEL_ID = "your-username/distilbert-agnews"
```

6. **Deploy.**

The first build takes roughly 5–10 minutes, most of it installing PyTorch.
Later pushes to `main` redeploy automatically in under a minute.

---

## Step 4 — Confirm the deployment is serving our model

Open the app and check the sidebar. It must show a **green** panel reading
*"Our fine-tuned DistilBERT model (from the Hub)"* with backend `hub`.

If it shows an orange panel instead, the application could not reach our model
and fell back. Open **How this model was chosen** in the sidebar; it lists
exactly what was tried and why each option was skipped. The usual causes:

| Sidebar shows | Cause | Fix |
|---|---|---|
| "No Hugging Face model name set" | The secret is missing or misspelled | Check `HUB_MODEL_ID` under Settings → Secrets |
| "Could not download ..." | Wrong repo name, or the repo is private | Check the name; make the repo public |
| "required library missing" | `transformers` or `torch` failed to install | Check the build log, then requirements.txt |

---

## Things that catch people out

**The CUDA wheel.** `requirements.txt` starts with
`--extra-index-url https://download.pytorch.org/whl/cpu`. Without it, pip
installs the GPU build of PyTorch, around 2.5 GB, and the build fails on
Community Cloud's size limit. Community Cloud has no GPU, so the CPU build is
what we want regardless.

**Cold starts.** Free apps sleep after a few days idle and take about a minute
to wake, plus the model download on a fresh container. **Open the app a few
minutes before the presentation**, not during it.

**First-request delay.** Downloading the model takes 30–60 seconds on first
start. `@st.cache_resource` means it happens once, not per click.

**Memory.** Community Cloud allows roughly 1 GB. DistilBERT on CPU uses about
400 MB once loaded, which is comfortable, but do not load a second model
alongside it.

**Secrets are not in Git.** `.streamlit/secrets.toml` is gitignored on purpose.
Community Cloud keeps its own copy, entered through the dashboard. Use
`.streamlit/secrets.toml.example` as the template.

---

## Fallback plan for the demonstration

If the hosted app misbehaves on the day, the application still runs locally
from the cloned repository with the model in `models/distilbert-agnews/`. Have
one laptop set up that way as a backup, and test it the day before.
