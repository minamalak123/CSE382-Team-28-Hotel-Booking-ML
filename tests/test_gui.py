"""Smoke tests for the Streamlit app: every floor renders, the lobby game scores, and the
check-in desk predicts. Uses Streamlit's headless test runner; skipped without Streamlit."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
MODELS_READY = all(Path(p).exists() for p in ("artifacts/classification/final_pipeline.joblib",
                                              "artifacts/regression/final_model.joblib",
                                              "artifacts/gmm_tuned.joblib"))


def test_every_floor_renders():
    from src.gui.app import CODES
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    for code in CODES:
        at.button(key=f"lift_{code}").click().run()
        assert not at.exception, f"{code}: {[e.value for e in at.exception]}"


@pytest.mark.skipif(not MODELS_READY, reason="saved models not built")
def test_lobby_game_scores_a_good_call():
    at = AppTest.from_file(APP, default_timeout=180).run()          # starts in the lobby, guest 1
    text = " ".join(m.value for m in at.markdown)
    assert "Rate clerk" in text and "Risk officer" in text and "Concierge" in text
    at.button(key="call_cover").click().run()                       # tour group: ~100% risk
    assert at.session_state["score"] == 100
    at.button(key="next_guest").click().run()
    assert at.session_state["guest"] == 1 and not at.exception


@pytest.mark.skipif(not MODELS_READY, reason="saved models not built")
def test_check_in_desk_predicts_a_typed_booking():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.button(key="lift_M").click().run()
    at.number_input(key="f_LeadTime").set_value(30)
    next(b for b in at.button if b.label == "Check in").click().run()
    assert not at.exception
    assert "desk_result" in at.session_state
    assert "Front-desk advice" in " ".join(m.value for m in at.markdown)
