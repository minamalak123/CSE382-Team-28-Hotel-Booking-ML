"""Inference from SAVED artifacts: nothing in this package trains a model at import or
prediction time. The GUI (src/gui) and any other front end call these functions.

    booking.py         one booking dict -> validated model-input frames (shared by all tasks)
    regression.py      ADR prediction       (artifacts/regression/final_model.joblib)
    clustering.py      guest-segment lookup (artifacts/<algorithm>_tuned.joblib)

IsCanceled prediction lives in src/classification/predict.py and is reused as it is.
"""
