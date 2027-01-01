"""
AG News Classifier - Streamlit interface.

Run it from the project root:

    streamlit run app/streamlit_app.py

The interface deliberately knows nothing about DistilBERT, tokenizers or
PyTorch. It asks predictor.load_predictor() for something that can classify
text and shows whatever comes back. That is what lets the same interface serve
the keyword placeholder today and the fine-tuned model tomorrow.

BCSC 4178 - Deep Learning | Group 7 | Member 6 (Application & Integration)
"""

from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow "streamlit run app/streamlit_app.py" and "python -m app" to both work.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    APP_SUBTITLE,
    APP_TITLE,
    COURSE_CODE,
    GROUP_NAME,
    LABEL_DESCRIPTIONS,
    LABEL_ICONS,
    LABELS,
    LOW_CONFIDENCE_THRESHOLD,
    MAX_CHARS,
    MIN_CHARS,
)
from predictor import load_predictor  # noqa: E402

EXAMPLES = {
    "Sports": "Kenya's marathon runners dominated the Berlin race, with the "
              "leading athlete finishing in a new course record.",
    "Business": "The central bank raised interest rates again this quarter in "
                "an effort to curb inflation, sending bank shares higher.",
    "Sci/Tech": "Researchers have unveiled a faster computer chip that they say "
                "cuts energy use in data centres by almost a third.",
    "World": "Leaders met at the United Nations this week to discuss peace talks "
             "and the return of refugees to the border region.",
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the classification model...")
def get_predictor():
    """Load the model once and reuse it for every visitor and every click.

    Without this cache Streamlit would reload the model on every keystroke,
    which for a transformer means several seconds each time.
    """
    return load_predictor()


# ---------------------------------------------------------------------------
# Interface pieces
# ---------------------------------------------------------------------------

def render_model_status(predictor, notes: list[str]) -> None:
    """Sidebar panel showing exactly which model is answering."""
    info = predictor.info

    st.sidebar.subheader("Model status")

    if info["trustworthy"]:
        st.sidebar.success(f"**{info['description']}**")
    else:
        st.sidebar.warning(f"**{info['description']}**")
        st.sidebar.caption(
            "The interface is fully working. Only the model behind it is a "
            "placeholder, so the predictions below are not our results yet."
        )

    st.sidebar.table(
        pd.DataFrame(
            {
                "Detail": ["Backend", "Source", "Architecture", "Parameters", "Max tokens"],
                "Value": [
                    info["backend"],
                    Path(str(info["source"])).name or str(info["source"]),
                    info["architecture"],
                    info["parameters"],
                    str(info["max_length"]),
                ],
            }
        ).set_index("Detail")
    )

    if notes:
        with st.sidebar.expander("How this model was chosen"):
            for note in notes:
                st.write(f"- {note}")

    if st.sidebar.button("Reload model", width="stretch"):
        get_predictor.clear()
        st.rerun()


def render_result(prediction) -> None:
    """Show one prediction: the winning category, the spread and any caveats."""
    icon = LABEL_ICONS.get(prediction.label, "")
    confident = prediction.confidence >= LOW_CONFIDENCE_THRESHOLD

    left, right = st.columns([2, 1])
    with left:
        st.markdown(f"### {icon} {prediction.label}")
        st.caption(LABEL_DESCRIPTIONS.get(prediction.label, ""))
    with right:
        st.metric("Confidence", f"{prediction.confidence:.1%}")

    if not confident:
        runner_up, runner_score = prediction.runner_up
        st.warning(
            f"This one is uncertain. **{prediction.label}** only just beat "
            f"**{runner_up}** ({runner_score:.1%}). Short or mixed-topic "
            "articles often sit between two categories."
        )

    st.markdown("**How the four categories scored**")
    chart_data = pd.DataFrame(
        {"Category": list(prediction.scores), "Probability": list(prediction.scores.values())}
    ).set_index("Category")
    st.bar_chart(chart_data, horizontal=True, height=220)

    with st.expander("Exact figures"):
        table = pd.DataFrame(
            [{"Category": name, "Probability": f"{score:.4f}", "Percent": f"{score:.2%}"}
             for name, score in prediction.ranked]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(f"Prediction took {prediction.latency_ms:.0f} ms.")

    for warning in prediction.warnings:
        st.info(warning)


def tab_single(predictor) -> None:
    """The main tab: paste one article, get one category."""
    st.write(
        "Paste a news article or headline below and the model will place it in "
        "one of four categories."
    )

    if "article_text" not in st.session_state:
        st.session_state.article_text = ""

    st.caption("Or start from an example:")
    columns = st.columns(len(EXAMPLES))
    for column, (name, text) in zip(columns, EXAMPLES.items()):
        if column.button(f"{LABEL_ICONS[name]} {name}", width="stretch"):
            st.session_state.article_text = text

    article = st.text_area(
        "News article",
        key="article_text",
        height=170,
        max_chars=MAX_CHARS,
        placeholder="Paste the article text here...",
        label_visibility="collapsed",
    )

    classify = st.button("Classify article", type="primary", width="stretch")

    if not classify:
        return

    text = article.strip()
    if len(text) < MIN_CHARS:
        st.error(
            f"Please enter at least {MIN_CHARS} characters. Very short fragments "
            "do not give the model enough context to work with."
        )
        return

    with st.spinner("Classifying..."):
        prediction = predictor.predict(text)

    st.divider()
    render_result(prediction)


def tab_batch(predictor) -> None:
    """Classify many articles at once, from a CSV file or pasted lines."""
    st.write(
        "Classify several articles at once. Useful for spot-checking the model "
        "against Member 3's cleaned test file."
    )

    source = st.radio(
        "Where should the articles come from?",
        ["Paste lines", "Upload a CSV file"],
        horizontal=True,
    )

    texts: list[str] = []

    if source == "Paste lines":
        pasted = st.text_area(
            "One article per line",
            height=160,
            placeholder="First headline...\nSecond headline...",
        )
        texts = [line.strip() for line in pasted.splitlines() if line.strip()]
    else:
        uploaded = st.file_uploader(
            "CSV file with a text column", type=["csv"],
            help="Works directly with ag_news_test_clean.csv from Member 3.",
        )
        if uploaded is not None:
            frame = pd.read_csv(StringIO(uploaded.getvalue().decode("utf-8")))
            column = st.selectbox("Which column holds the article text?", list(frame.columns))
            most = min(500, len(frame))
            limit = st.slider("How many rows to classify", 1, most, min(25, most)) if most > 1 else most
            texts = frame[column].astype(str).head(limit).tolist()

    if not texts:
        return

    if not st.button(f"Classify {len(texts)} articles", type="primary"):
        return

    with st.spinner(f"Classifying {len(texts)} articles..."):
        predictions = predictor.predict_batch(texts)

    results = pd.DataFrame(
        [
            {
                "Article": text[:110] + ("..." if len(text) > 110 else ""),
                "Predicted": prediction.label,
                "Confidence": round(prediction.confidence, 4),
                **{f"P({name})": round(score, 4) for name, score in prediction.scores.items()},
            }
            for text, prediction in zip(texts, predictions)
        ]
    )

    st.divider()
    st.dataframe(results, hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("**Predicted category counts**")
        counts = results["Predicted"].value_counts().reindex(LABELS).fillna(0)
        st.bar_chart(counts, height=240)
    with right:
        st.markdown("**Confidence summary**")
        st.metric("Mean confidence", f"{results['Confidence'].mean():.1%}")
        st.metric(
            "Low-confidence articles",
            f"{(results['Confidence'] < LOW_CONFIDENCE_THRESHOLD).sum()} of {len(results)}",
        )

    st.download_button(
        "Download results as CSV",
        results.to_csv(index=False).encode("utf-8"),
        file_name="group7_batch_predictions.csv",
        mime="text/csv",
        width="stretch",
    )


def tab_about(predictor) -> None:
    """Project context, so the application explains itself during the demo."""
    st.write(
        "This application is the final deliverable of our group project. It "
        "takes a news article and predicts which of four AG News categories it "
        "belongs to, using a transformer model fine-tuned on that dataset."
    )

    st.markdown("**The four categories**")
    st.dataframe(
        pd.DataFrame(
            [
                {"Category": f"{LABEL_ICONS[name]} {name}", "Covers": LABEL_DESCRIPTIONS[name]}
                for name in LABELS
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown("**How a prediction is made**")
    st.markdown(
        "1. Extra whitespace is removed from the article text.\n"
        "2. The tokenizer splits it into word pieces and truncates to 128 tokens.\n"
        "3. DistilBERT's encoder layers build a representation of the article.\n"
        "4. A classification head turns the `[CLS]` output into four scores.\n"
        "5. Softmax converts those scores into the probabilities shown above."
    )

    st.markdown("**Division of work**")
    st.dataframe(
        pd.DataFrame(
            [
                {"Member": "1", "Responsibility": "Transformer architecture"},
                {"Member": "2", "Responsibility": "Attention mechanisms"},
                {"Member": "3", "Responsibility": "Dataset preparation"},
                {"Member": "4", "Responsibility": "Model development and fine-tuning"},
                {"Member": "5", "Responsibility": "Testing and evaluation"},
                {"Member": "6", "Responsibility": "Application development and integration"},
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    st.caption(f"{COURSE_CODE} | {GROUP_NAME}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="\U0001F4F0", layout="centered")

    st.title(APP_TITLE)
    st.caption(f"{APP_SUBTITLE} | {GROUP_NAME} | {COURSE_CODE}")

    predictor, notes = get_predictor()
    render_model_status(predictor, notes)

    single, batch, about = st.tabs(["Classify an article", "Classify a batch", "About"])
    with single:
        tab_single(predictor)
    with batch:
        tab_batch(predictor)
    with about:
        tab_about(predictor)


if __name__ == "__main__":
    main()
