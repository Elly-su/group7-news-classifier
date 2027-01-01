"""
The prediction layer that sits between the trained model and the interface.

Why this file exists
--------------------
The Streamlit interface never loads a model directly. It asks this module for
a predictor and then only calls ``predict()``. That keeps the interface working
no matter which model is behind it, and it means the fine-tuned model can be
dropped in later without changing a single line of interface code.

Three backends are supported:

  finetuned  Our own fine-tuned DistilBERT, loaded from a local folder.
             This is the one we ship.
  baseline   A public AG News checkpoint pulled from the Hugging Face Hub.
             A stand-in for demonstrations before our model is ready.
  stub       A small offline keyword rule. No downloads, no PyTorch.
             It exists so the interface can always be shown and tested.

The backend is chosen automatically in that order of preference, so the
application upgrades itself the moment a real model appears in models/.

BCSC 4178 - Deep Learning | Group 7 | Member 6 (Application & Integration)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from config import (
    BASELINE_MODEL_NAME,
    HUB_MODEL_ID,
    LABELS,
    MAX_LENGTH,
    MODEL_BACKEND,
    MODEL_DIR,
)


# ---------------------------------------------------------------------------
# The result object every backend must return
# ---------------------------------------------------------------------------

@dataclass
class Prediction:
    """One classification result.

    This is the contract between the model and the interface. Any backend,
    present or future, returns exactly this.
    """

    label: str                      # the winning category, e.g. "Sports"
    confidence: float               # probability of the winning category, 0-1
    scores: dict[str, float]        # every category and its probability
    backend: str                    # which backend produced this
    latency_ms: float = 0.0         # how long the prediction took
    warnings: list[str] = field(default_factory=list)

    @property
    def ranked(self) -> list[tuple[str, float]]:
        """Categories sorted from most to least likely."""
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)

    @property
    def runner_up(self) -> tuple[str, float]:
        """The second most likely category, useful for discussing confusion."""
        return self.ranked[1]


class ModelNotAvailable(RuntimeError):
    """Raised when a requested backend cannot be loaded."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _clean(text: str) -> str:
    """Apply the same whitespace tidy-up Member 3 applied to the training data.

    Serving text must be prepared the way training text was prepared, or the
    model sees something slightly different from what it learned on.
    """
    return re.sub(r"\s+", " ", str(text)).strip()


def _softmax(logits: Sequence[float]) -> list[float]:
    """Turn raw model scores into probabilities without needing NumPy."""
    biggest = max(logits)
    exps = [pow(2.718281828459045, value - biggest) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


# ---------------------------------------------------------------------------
# Backend 1: our fine-tuned model
# ---------------------------------------------------------------------------

class FineTunedPredictor:
    """Serves the DistilBERT model fine-tuned by Member 4.

    Expects ``model_dir`` to be a normal Hugging Face folder, that is the
    output of ``model.save_pretrained(dir)`` and ``tokenizer.save_pretrained(dir)``.
    """

    name = "finetuned"

    def __init__(self, model_dir: Path = MODEL_DIR):
        # Imported here rather than at the top of the file so that the stub
        # backend works on a machine with no PyTorch installed.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.model_dir = Path(model_dir)

        if not self.model_dir.exists():
            raise ModelNotAvailable(f"No model folder at {self.model_dir}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.eval()

        # Read the category names out of the model itself rather than trusting
        # our own list. If Member 4 saved them in a different order, this is
        # where we find out instead of silently mislabelling every prediction.
        id2label = getattr(self.model.config, "id2label", None) or {}
        self.labels = [id2label[i] for i in sorted(id2label)] if id2label else list(LABELS)

        if len(self.labels) != len(LABELS):
            raise ModelNotAvailable(
                f"Model predicts {len(self.labels)} categories, expected {len(LABELS)}"
            )

        # A model saved without id2label reports LABEL_0, LABEL_1 and so on.
        # Fall back to our own names in that case, and say so.
        self.label_warning = ""
        if all(label.upper().startswith("LABEL_") for label in self.labels):
            self.labels = list(LABELS)
            self.label_warning = (
                "The model was saved without category names, so the standard "
                "AG News order (World, Sports, Business, Sci/Tech) is assumed."
            )

    def predict_batch(self, texts: Iterable[str]) -> list[Prediction]:
        cleaned = [_clean(t) for t in texts]
        started = time.perf_counter()

        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            logits = self.model(**encoded).logits

        probabilities = self._torch.softmax(logits, dim=-1).tolist()
        elapsed = (time.perf_counter() - started) * 1000 / max(len(cleaned), 1)

        results = []
        for row, original in zip(probabilities, cleaned):
            scores = dict(zip(self.labels, row))
            winner = max(scores, key=scores.get)
            warnings = [self.label_warning] if self.label_warning else []
            if len(self.tokenizer.encode(original)) > MAX_LENGTH:
                warnings.append(
                    f"Article longer than {MAX_LENGTH} tokens; only the start was read."
                )
            results.append(
                Prediction(
                    label=winner,
                    confidence=scores[winner],
                    scores=scores,
                    backend=self.name,
                    latency_ms=elapsed,
                    warnings=warnings,
                )
            )
        return results

    def predict(self, text: str) -> Prediction:
        return self.predict_batch([text])[0]

    @property
    def info(self) -> dict:
        return {
            "backend": self.name,
            "status": "ready",
            "description": "Our fine-tuned DistilBERT model",
            "source": str(self.model_dir),
            "architecture": getattr(self.model.config, "model_type", "unknown"),
            "parameters": f"{sum(p.numel() for p in self.model.parameters()):,}",
            "max_length": MAX_LENGTH,
            "trustworthy": True,
        }


# ---------------------------------------------------------------------------
# Backends 2 and 3: models downloaded from the Hugging Face Hub
# ---------------------------------------------------------------------------

class _RemotePredictor(FineTunedPredictor):
    """Shared loading code for any model fetched from the Hugging Face Hub.

    Prediction works exactly as it does for a local model, so everything except
    the loading step is inherited from FineTunedPredictor.
    """

    name = "remote"
    label_warning = ""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.model_dir = model_name

        if not model_name:
            raise ModelNotAvailable("No Hugging Face model name configured")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        except Exception as error:  # no internet, private repo, or a typo
            raise ModelNotAvailable(f"Could not download {model_name}: {error}") from error

        self.model.eval()
        id2label = getattr(self.model.config, "id2label", None) or {}
        self.labels = [id2label[i] for i in sorted(id2label)] if id2label else list(LABELS)
        if len(self.labels) != len(LABELS):
            raise ModelNotAvailable(
                f"{model_name} predicts {len(self.labels)} categories, expected {len(LABELS)}"
            )


class HubPredictor(_RemotePredictor):
    """Serves our own fine-tuned model from the Hugging Face Hub.

    This is the backend Streamlit Community Cloud uses. The deployed app has no
    models/ folder, because the weights are too large to commit to Git, so it
    downloads our published model on first start instead.
    """

    name = "hub"

    def __init__(self, model_name: str = HUB_MODEL_ID):
        super().__init__(model_name)

    @property
    def info(self) -> dict:
        return {
            "backend": self.name,
            "status": "ready",
            "description": "Our fine-tuned DistilBERT model (from the Hub)",
            "source": str(self.model_dir),
            "architecture": getattr(self.model.config, "model_type", "unknown"),
            "parameters": f"{sum(p.numel() for p in self.model.parameters()):,}",
            "max_length": MAX_LENGTH,
            "trustworthy": True,
        }


class BaselinePredictor(_RemotePredictor):
    """Downloads a public AG News model so the interface can be demonstrated.

    This is a placeholder. Results from this backend must never be reported as
    our group's results.
    """

    name = "baseline"
    label_warning = (
        "This is a public model standing in for our own. Replace it with "
        "Member 4's model before the final submission."
    )

    def __init__(self, model_name: str = BASELINE_MODEL_NAME):
        super().__init__(model_name)

    @property
    def info(self) -> dict:
        return {
            "backend": self.name,
            "status": "stand-in",
            "description": "Public AG News checkpoint (not our model)",
            "source": str(self.model_dir),
            "architecture": getattr(self.model.config, "model_type", "unknown"),
            "parameters": f"{sum(p.numel() for p in self.model.parameters()):,}",
            "max_length": MAX_LENGTH,
            "trustworthy": False,
        }


# ---------------------------------------------------------------------------
# Backend 4: offline keyword rule
# ---------------------------------------------------------------------------

class StubPredictor:
    """A deliberately simple keyword rule, used when no model is available.

    It is not a deep learning model and makes no claim to be one. Its only jobs
    are to keep the interface runnable on any machine and to give the
    integration tests something deterministic to check.
    """

    name = "stub"

    KEYWORDS: dict[str, tuple[str, ...]] = {
        "World": (
            "united nations", "president", "minister", "election", "peace", "war",
            "troops", "border", "refugee", "embassy", "summit", "diplomat",
            "parliament", "protest", "treaty", "killed", "military",
        ),
        "Sports": (
            "match", "cup", "league", "coach", "striker", "goal", "olympic",
            "marathon", "tournament", "champion", "athlete", "season", "fixture",
            "defeated", "final", "race", "team", "player", "scored", "runners",
        ),
        "Business": (
            "market", "shares", "profit", "revenue", "earnings", "inflation",
            "bank", "economy", "investors", "stocks", "merger", "trade",
            "interest rates", "quarterly", "shareholders", "acquisition", "price",
        ),
        "Sci/Tech": (
            "software", "computer", "chip", "internet", "research", "scientists",
            "satellite", "data", "technology", "launch", "study", "space",
            "artificial intelligence", "microsoft", "google", "security flaw",
            "telescope", "researchers", "device",
        ),
    }

    def predict_batch(self, texts: Iterable[str]) -> list[Prediction]:
        return [self.predict(text) for text in texts]

    def predict(self, text: str) -> Prediction:
        started = time.perf_counter()
        lowered = _clean(text).lower()

        # Count how many of each category's keywords appear.
        hits = {
            label: sum(1 for word in words if word in lowered)
            for label, words in self.KEYWORDS.items()
        }

        # A flat 1 is added to every category so the result is always a valid
        # probability distribution, even when nothing matches at all.
        raw = [hits[label] * 2.0 + 1.0 for label in LABELS]
        probabilities = [value / sum(raw) for value in raw]
        scores = dict(zip(LABELS, probabilities))
        winner = max(scores, key=scores.get)

        return Prediction(
            label=winner,
            confidence=scores[winner],
            scores=scores,
            backend=self.name,
            latency_ms=(time.perf_counter() - started) * 1000,
            warnings=[
                "Running on the offline keyword rule, not a trained model. "
                "Predictions are for interface testing only."
            ],
        )

    @property
    def info(self) -> dict:
        return {
            "backend": self.name,
            "status": "placeholder",
            "description": "Offline keyword rule (no model loaded)",
            "source": "app/predictor.py",
            "architecture": "keyword matching",
            "parameters": "0",
            "max_length": "unlimited",
            "trustworthy": False,
        }


# ---------------------------------------------------------------------------
# Choosing a backend
# ---------------------------------------------------------------------------

def model_is_present(model_dir: Path = MODEL_DIR) -> bool:
    """True when a folder looks like a saved Hugging Face model.

    Checks for the config file and at least one weights file, because a folder
    holding only a tokenizer will fail much later and much less clearly.
    """
    model_dir = Path(model_dir)
    if not (model_dir / "config.json").exists():
        return False
    weights = ("model.safetensors", "pytorch_model.bin", "tf_model.h5")
    return any((model_dir / name).exists() for name in weights)


def load_predictor(backend: str = MODEL_BACKEND, model_dir: Path = MODEL_DIR):
    """Return the best predictor available, with the reasons it settled there.

    Returns a tuple of ``(predictor, notes)`` where ``notes`` is a list of
    plain-English lines describing what was tried. The interface shows these
    so that nobody has to guess which model is answering.
    """
    notes: list[str] = []

    default_order = ["finetuned", "hub", "baseline", "stub"]
    order = {
        "auto": default_order,
        "finetuned": ["finetuned"],
        "hub": ["hub"],
        "baseline": ["baseline"],
        "stub": ["stub"],
    }.get(backend, default_order)

    for choice in order:
        try:
            if choice == "finetuned":
                if not model_is_present(model_dir):
                    notes.append(f"No fine-tuned model found in {model_dir}.")
                    continue
                return FineTunedPredictor(model_dir), notes

            if choice == "hub":
                if not HUB_MODEL_ID:
                    notes.append(
                        "No Hugging Face model name set, so the Hub was not tried. "
                        "Set HUB_MODEL_ID once our model is published."
                    )
                    continue
                notes.append(f"Downloading our published model {HUB_MODEL_ID}.")
                return HubPredictor(), notes

            if choice == "baseline":
                notes.append("Trying the public stand-in checkpoint.")
                return BaselinePredictor(), notes

            if choice == "stub":
                notes.append("Falling back to the offline keyword rule.")
                return StubPredictor(), notes

        except ModelNotAvailable as error:
            notes.append(str(error))
        except ImportError as error:
            notes.append(f"{choice}: required library missing ({error}).")
        except Exception as error:  # noqa: BLE001 - the interface must still start
            notes.append(f"{choice}: failed to load ({type(error).__name__}: {error}).")

    # Only reachable when a specific backend was demanded and it failed.
    notes.append("Using the keyword rule because the requested backend failed.")
    return StubPredictor(), notes
