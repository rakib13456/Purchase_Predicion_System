import warnings
from collections import UserList

import joblib
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning


def _install_remainder_compat():
    """Restore the sklearn class used by pickles created with sklearn <= 1.6."""
    import sklearn.compose._column_transformer as ct

    if hasattr(ct, "_RemainderColsList"):
        return

    class _RemainderColsList(UserList):
        """Stand-in for the class removed in newer scikit-learn versions."""

        def __init__(
            self,
            columns,
            *,
            future_dtype=None,
            warning_was_emitted=False,
            warning_enabled=True,
        ):
            super().__init__(columns)
            self.future_dtype = future_dtype
            self.warning_was_emitted = warning_was_emitted
            self.warning_enabled = warning_enabled

    ct._RemainderColsList = _RemainderColsList


def load_saved(path):
    try:
        return joblib.load(path)
    except AttributeError as exc:
        if "_RemainderColsList" not in str(exc):
            raise
        _install_remainder_compat()
        return joblib.load(path)


# The bundled model was pickled with scikit-learn 1.6.1. Loading it with a
# newer version works, but emits one InconsistentVersionWarning per estimator.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", InconsistentVersionWarning)
    saved = load_saved("purchase_model.joblib")

model, defaults = saved["model"], saved["defaults"]

st.title("Customer Purchase Prediction System")
st.write("Random Forest model: enter the browsing session details.")

values = dict(defaults)
values["ProductRelated"] = st.number_input("Product pages visited", 0, 1000, 20)
values["ProductRelated_Duration"] = st.number_input("Time on product pages (seconds)", 0.0, 70000.0, 800.0)
values["PageValues"] = st.number_input("Page value", 0.0, 400.0, 0.0)
values["BounceRates"] = st.slider("Bounce rate", 0.0, 0.2, 0.01, 0.005, format="%.3f")
values["ExitRates"] = st.slider("Exit rate", 0.0, 0.2, 0.03, 0.005, format="%.3f")
values["Month"] = st.selectbox("Month", ["Feb","Mar","May","June","Jul","Aug","Sep","Oct","Nov","Dec"], index=8)
values["VisitorType"] = st.selectbox("Visitor type", ["Returning_Visitor","New_Visitor","Other"])

if st.button("Predict"):
    row = pd.DataFrame([values])[list(defaults)]
    prob = model.predict_proba(row)[0, 1]
    if model.predict(row)[0] == 1:
        st.success(f"Purchase (probability {prob:.1%})")
    else:
        st.warning(f"No Purchase (purchase probability {prob:.1%})")
