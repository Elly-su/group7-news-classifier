"""
Central settings for the Group 7 news classification application.

Everything the rest of the application needs to know about paths, labels and
model selection lives here, so nothing else has to hard-code a file path.

BCSC 4178 - Deep Learning | Group 7 | Member 6 (Application & Integration)
"""

import os
from pathlib import Path


def _setting(name: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets first, then the environment.

    Streamlit Community Cloud supplies configuration through Settings ->
    Secrets, while locally we use environment variables. Checking both means
    the same code runs in both places.

    Wrapped in try/except because this module is also imported by the tests,
    where Streamlit is not running and touching st.secrets would raise.
    """
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # noqa: BLE001 - no Streamlit, or no secrets file
        pass
    return os.environ.get(name, default)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# app/config.py -> app/ -> project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where Member 4's fine-tuned model is expected to live. The folder must be a
# standard Hugging Face save_pretrained() directory (see docs/INTEGRATION.md).
MODEL_DIR = Path(_setting("MODEL_DIR") or PROJECT_ROOT / "models" / "distilbert-agnews")

# Cleaned CSV files produced by Member 3, used by the batch tab as sample data.
TRAIN_CSV = PROJECT_ROOT / "data" / "ag_news_train_clean.csv"
TEST_CSV = PROJECT_ROOT / "data" / "ag_news_test_clean.csv"


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

# The order matters: index 0-3 must match the AG News label ids used by
# Member 3 when preparing the data and by Member 4 when training.
LABELS = ["World", "Sports", "Business", "Sci/Tech"]

LABEL_DESCRIPTIONS = {
    "World": "International news, politics, conflict and diplomacy",
    "Sports": "Matches, athletes, teams and competitions",
    "Business": "Markets, companies, earnings and the economy",
    "Sci/Tech": "Science, technology, research and computing",
}

LABEL_ICONS = {
    "World": "\U0001F30D",      # globe
    "Sports": "\U0001F3C3",     # runner
    "Business": "\U0001F4C8",   # chart increasing
    "Sci/Tech": "\U0001F52C",   # microscope
}


# ---------------------------------------------------------------------------
# Model behaviour
# ---------------------------------------------------------------------------

# Same truncation limit Member 4 used during fine-tuning. Keeping these in step
# matters: a model fine-tuned at 128 tokens should be served at 128 tokens.
MAX_LENGTH = 128

# Which backend to use. Leave as "auto" and the application picks the best one
# that is actually available:
#   finetuned -> our own model in MODEL_DIR (preferred, used locally)
#   hub       -> our own model downloaded from the Hugging Face Hub
#                (this is the one Streamlit Community Cloud uses, because the
#                weights are too large to live in the Git repository)
#   baseline  -> a public AG News checkpoint, a stand-in for demonstrations
#   stub      -> an offline keyword rule, so the interface always runs
# Override with, for example:  MODEL_BACKEND=stub streamlit run app/streamlit_app.py
MODEL_BACKEND = _setting("MODEL_BACKEND", "auto")

# Our own model published on the Hugging Face Hub, as "username/repo-name".
# Set this once the model is uploaded. On Streamlit Community Cloud it is set
# under Settings -> Secrets rather than as an environment variable; the
# application reads it from either place.
HUB_MODEL_ID = _setting("HUB_MODEL_ID")

# Public checkpoint used only as a stand-in while we wait for our own model.
# It must never be presented as our result in the report.
BASELINE_MODEL_NAME = _setting(
    "BASELINE_MODEL_NAME", "mrm8488/distilroberta-finetuned-age_news-classification"
)

# Minimum confidence below which the application warns the user that the
# prediction is weak rather than stating it plainly.
LOW_CONFIDENCE_THRESHOLD = 0.60

# Guard rails for the text box.
MIN_CHARS = 15
MAX_CHARS = 5000


# ---------------------------------------------------------------------------
# Application metadata (shown in the interface and the report)
# ---------------------------------------------------------------------------

APP_TITLE = "AG News Classifier"
APP_SUBTITLE = "Transformer-based news categorisation"
GROUP_NAME = "Group 7"
COURSE_CODE = "BCSC 4178 - Deep Learning"
