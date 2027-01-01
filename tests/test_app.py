"""Drives the real interface on the placeholder model.

Run from the project root:  python tests/test_app.py
"""

import os
from pathlib import Path

os.environ["MODEL_BACKEND"] = "stub"

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def press(app, label):
    next(b for b in app.button if label in b.label).click()
    app.run()
    assert not app.exception, app.exception


def test_interface():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception, app.exception

    press(app, "Business")                    # example button fills the box
    assert "interest rates" in app.text_area[0].value
    press(app, "Classify article")
    assert app.metric, "No result shown"

    app.text_area[0].set_value("hi")          # too short: error, not a crash
    press(app, "Classify article")
    assert app.error

    app.text_area[1].set_value("The team won the cup\nShares fell on weak profit").run()
    press(app, "Classify 2 articles")         # batch screen
    assert any("Predicted" in d.value.columns for d in app.dataframe)


if __name__ == "__main__":
    test_interface()
    print("Interface test passed.")
