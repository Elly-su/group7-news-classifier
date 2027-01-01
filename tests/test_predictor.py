"""
Integration tests for the prediction layer.

Run from the project root:

    python tests/test_predictor.py      # plain run, no extra libraries
    pytest tests/                       # if pytest is installed

These tests check the contract between the model and the interface, not the
accuracy of the model. They pass on the keyword placeholder and must keep
passing once Member 4's model is in place, which is exactly how we know the
swap-over worked.

BCSC 4178 - Deep Learning | Group 7 | Member 6
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from config import LABELS, MODEL_DIR  # noqa: E402
from predictor import (  # noqa: E402
    Prediction,
    StubPredictor,
    load_predictor,
    model_is_present,
)

SAMPLES = {
    "Sports": "The striker scored twice as his team defeated the league champions in the cup final.",
    "Business": "Shares fell after the bank reported lower quarterly profit and warned about inflation.",
    "Sci/Tech": "Scientists published research on a new computer chip that speeds up data processing.",
    "World": "The United Nations summit brought together leaders to discuss peace talks at the border.",
}


# ---------------------------------------------------------------------------
# Contract tests: any backend must satisfy these
# ---------------------------------------------------------------------------

def check_prediction_shape(prediction: Prediction) -> None:
    """Whatever the backend, a prediction must be usable by the interface."""
    assert isinstance(prediction, Prediction), "predict() must return a Prediction"
    assert prediction.label in LABELS, f"Unknown category: {prediction.label}"
    assert set(prediction.scores) == set(LABELS), "Every category needs a score"
    assert abs(sum(prediction.scores.values()) - 1.0) < 1e-4, "Scores must sum to 1"
    assert 0.0 <= prediction.confidence <= 1.0, "Confidence must be a probability"
    assert prediction.confidence == max(prediction.scores.values()), \
        "Confidence must be the winning category's score"
    assert len(prediction.ranked) == len(LABELS), "Ranking must cover all categories"


def test_stub_satisfies_contract() -> None:
    predictor = StubPredictor()
    for text in SAMPLES.values():
        check_prediction_shape(predictor.predict(text))


def test_stub_handles_awkward_input() -> None:
    """Empty, tiny and very long inputs must not crash the interface."""
    predictor = StubPredictor()
    for text in ["", "   ", "a", "news " * 2000, "1234567890", "!!!???"]:
        check_prediction_shape(predictor.predict(text))


def test_batch_matches_single() -> None:
    """Batch mode must agree with single mode, or the two tabs disagree."""
    predictor = StubPredictor()
    texts = list(SAMPLES.values())
    batch = predictor.predict_batch(texts)
    assert len(batch) == len(texts), "One result per input"
    for text, batched in zip(texts, batch):
        assert predictor.predict(text).label == batched.label, \
            "Single and batch predictions disagree"


def test_loader_always_returns_something() -> None:
    """The interface must start even with no model and no internet."""
    predictor, notes = load_predictor(backend="stub")
    check_prediction_shape(predictor.predict(SAMPLES["Sports"]))
    assert isinstance(notes, list), "Loader must report how it chose"
    assert predictor.info["backend"] == "stub"


def test_info_is_complete() -> None:
    """The sidebar reads these keys, so every backend must provide them."""
    required = {
        "backend", "status", "description", "source",
        "architecture", "parameters", "max_length", "trustworthy",
    }
    assert required <= set(StubPredictor().info), "Backend info is missing keys"


def test_model_detection_rejects_incomplete_folder(tmp_path: Path | None = None) -> None:
    """A folder with only a tokenizer must not be mistaken for a model."""
    import tempfile

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        assert not model_is_present(folder), "Empty folder should not count"
        (folder / "tokenizer_config.json").write_text("{}")
        assert not model_is_present(folder), "Tokenizer alone should not count"
        (folder / "config.json").write_text("{}")
        assert not model_is_present(folder), "Config without weights should not count"
        (folder / "model.safetensors").write_bytes(b"0")
        assert model_is_present(folder), "Config plus weights should count"


# ---------------------------------------------------------------------------
# Accuracy check: only meaningful once a real model is installed
# ---------------------------------------------------------------------------

def test_real_model_if_available() -> None:
    """Once Member 4's model is in place, it must get the four samples right."""
    if not model_is_present(MODEL_DIR):
        print(f"  skipped - no model in {MODEL_DIR}")
        return

    predictor, _ = load_predictor(backend="finetuned")
    wrong = []
    for expected, text in SAMPLES.items():
        prediction = predictor.predict(text)
        check_prediction_shape(prediction)
        if prediction.label != expected:
            wrong.append(f"{expected} -> {prediction.label} ({prediction.confidence:.1%})")

    assert not wrong, "Fine-tuned model misclassified clear samples: " + "; ".join(wrong)


# ---------------------------------------------------------------------------
# Plain runner, so nobody needs pytest installed
# ---------------------------------------------------------------------------

def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failures = 0

    print(f"Running {len(tests)} tests\n")
    for test in tests:
        try:
            test()
        except AssertionError as error:
            failures += 1
            print(f"  FAIL  {test.__name__}\n        {error}")
        except Exception as error:  # noqa: BLE001
            failures += 1
            print(f"  ERROR {test.__name__}\n        {type(error).__name__}: {error}")
        else:
            print(f"  pass  {test.__name__}")

    print()
    if failures:
        print(f"{failures} of {len(tests)} tests failed.")
    else:
        print(f"All {len(tests)} tests passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
