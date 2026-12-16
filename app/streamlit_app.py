"""
app/streamlit_app.py  -  Dashboard for the network intrusion detection project.

Run from the project folder:
    streamlit run app/streamlit_app.py
"""

import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader import load_dataset
from preprocessor import LABEL_COLUMN
from results import load_last_run, run_training

# Red is used only for attacks, so it always means the same thing.
ATTACK, NORMAL, ACCENT, INK, QUIET = \
    "#C93A22", "#A9BEC7", "#1F5F7A", "#16242B", "#51666F"

st.set_page_config(page_title="Network intrusion detection", layout="wide")
st.html("""
<style>
  .block-container { max-width: 1120px; padding-top: 5.5rem; }
  h1 { font-size: 2.5rem !important; letter-spacing: -0.02em; }
  h2 { font-size: 1.45rem !important; padding-top: 1.6rem !important; }
  .verdict { border-radius: 6px; padding: 1.5rem 1.75rem; color: #fff; }
  .verdict strong { display: block; font-size: 2.1rem; line-height: 1.2; }
  .verdict span { font-size: 1.05rem; }
</style>
""")


# -- Helpers -------------------------------------------------------------------
def current_run():
    if "run" not in st.session_state:
        st.session_state.run = load_last_run()
    return st.session_state.run


def need_run():
    """Return the trained run, or point the user to the training page."""
    run = current_run()
    if run is None:
        st.info("No models have been trained yet. Train them first, "
                "then come back to this page.")
        st.page_link(PAGES["train"], label="Go to Train")
        st.stop()
    return run


@st.cache_data(show_spinner="Loading the data")
def read_data(folder, fraction):
    return load_dataset(data_dir=os.path.join(ROOT, folder),
                        sample_frac=None if fraction == 1 else fraction)


def data_settings():
    left, right = st.columns(2)
    folder = left.text_input("Data folder", value=st.session_state.get("folder", "data"))
    percent = right.slider("Share of the data to use", 5, 100,
                           st.session_state.get("percent", 10), 5, format="%d%%")
    st.session_state.folder, st.session_state.percent = folder, percent
    return folder, percent / 100


def read_or_stop(folder, fraction):
    try:
        return read_data(folder, fraction)
    except FileNotFoundError:
        st.warning(f"There are no CSV files in the folder '{folder}'. Download "
                   "CICIDS2017 and put its CSV files there.")
        st.stop()


def is_attack(labels):
    return pd.Series(labels).astype(str).str.upper().ne("BENIGN").to_numpy()


def readable(label):
    return {"BENIGN": "Normal", "ATTACK": "Attack"}.get(str(label).upper(), str(label))


def show(chart, height):
    st.altair_chart(
        chart.properties(height=height)
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor=INK, titleColor=QUIET, gridColor="#DCE5E9",
                        domain=False, ticks=False, labelFontSize=13,
                        titleFontSize=13, titleFontWeight="normal", labelLimit=260)
        .configure_legend(labelColor=INK, labelFontSize=13, title=None, orient="top"),
        width="stretch")


def bars(df, value, label, color, fmt, height, scale=alt.Undefined):
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=list(df[label]), title=None),
        x=alt.X(f"{value}:Q", title=None, axis=None, scale=scale))
    show(base.mark_bar(size=20).encode(color=color)
         + base.mark_text(align="left", dx=6, fontSize=13, color=INK)
               .encode(text=alt.Text(f"{value}:Q", format=fmt)), height)


# -- Pages ---------------------------------------------------------------------
def overview():
    st.title("Network intrusion detection")
    st.write("This project learns what network attacks look like from recorded "
             "traffic, then labels new traffic as normal or as a type of attack.")
    run = need_run()
    best = run["scores"].index[0]

    st.header("What the best model sees")
    rng = np.random.default_rng(7)
    n = min(300, len(run["y_test"]))
    pick = rng.choice(len(run["y_test"]), n, replace=False)
    names = run["encoder"].classes_
    pred, true = names[run["predictions"][best][pick]], names[run["y_test"][pick]]
    flows = pd.DataFrame({
        "Flow": range(1, n + 1),
        "Result": np.where(is_attack(pred), "Attack", "Normal"),
        "Predicted": [readable(x) for x in pred],
        "Actual": [readable(x) for x in true]})
    flows["size"] = np.where(flows["Result"] == "Attack", 1.0, 0.45)
    show(alt.Chart(flows).mark_bar().encode(
        x=alt.X("Flow:O", axis=None, scale=alt.Scale(paddingInner=0.35)),
        y=alt.Y("size:Q", axis=None, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Result:N", scale=alt.Scale(
            domain=["Normal", "Attack"], range=[NORMAL, ATTACK])),
        tooltip=["Flow", "Predicted", "Actual"]), 190)
    wrong = int((pred != true).sum())
    st.write(f"Each line is one connection from the test data. {best} marked "
             f"**{int(is_attack(pred).sum())} of {n}** as attacks and labelled "
             f"**{wrong}** incorrectly. Hover over a line to see its type.")

    st.header("How the models compare")
    table = run["scores"].reset_index()
    table["best"] = table["Model"] == best
    bars(table, "F1-score", "Model",
         alt.condition("datum.best", alt.value(ACCENT), alt.value(NORMAL)),
         ".3f", 210, alt.Scale(domain=[0, 1.08]))
    st.caption(f"F1-score on {len(run['y_test']):,} test connections the models did "
               "not train on. It is weighted, so common traffic counts most. "
               "1.000 is perfect.")


def data():
    st.title("Data")
    st.write("CICIDS2017 contains recorded network connections, called flows. "
             "Each one is already labelled as normal or as a type of attack.")
    folder, fraction = data_settings()
    df = read_or_stop(folder, fraction)

    st.header(f"{len(df):,} flows loaded")
    tab1, tab2, tab3 = st.tabs(["Traffic types", "Related features", "Rows"])
    with tab1:
        counts = df[LABEL_COLUMN].value_counts().rename_axis("label").reset_index(name="Flows")
        counts["Type"] = counts["label"].map(readable)
        counts["attack"] = is_attack(counts["label"])
        bars(counts, "Flows", "Type",
             alt.condition("datum.attack", alt.value(ATTACK), alt.value(NORMAL)),
             ",", 34 * len(counts) + 20,
             alt.Scale(domain=[0, int(counts["Flows"].max() * 1.12)]))
    with tab2:
        num = df.select_dtypes("number").replace([np.inf, -np.inf], np.nan)
        cols = num.var().nlargest(12).index
        corr = num[cols].corr().rename_axis("a").reset_index().melt(
            "a", var_name="b", value_name="Correlation")
        show(alt.Chart(corr).mark_rect().encode(
            x=alt.X("b:N", title=None, sort=list(cols), axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("a:N", title=None, sort=list(cols)),
            color=alt.Color("Correlation:Q", scale=alt.Scale(
                domain=[-1, 0, 1], range=["#8A6A1F", "#F5F8F9", ACCENT])),
            tooltip=["a", "b", alt.Tooltip("Correlation:Q", format=".2f")]), 520)
        st.caption("The 12 features that vary most. Darker blue means two features "
                   "rise and fall together.")
    with tab3:
        st.dataframe(df.head(100), width="stretch", hide_index=True)


def train():
    st.title("Train")
    st.write("Trains five models on 80% of the data and tests them on the other 20%.")
    folder, fraction = data_settings()
    binary = st.checkbox("Only separate normal from attack, without naming the attack type")
    if st.button("Train models", type="primary"):
        df = read_or_stop(folder, fraction)
        with st.status("Training", expanded=True) as status:
            st.session_state.run = run_training(df.copy(), binary, on_step=st.write)
            status.update(label="Models trained", state="complete", expanded=False)
    st.caption("Using 10% of CICIDS2017 can take several minutes. "
               "Results are saved for next time.")

    run = current_run()
    if run is None:
        return
    st.header("Results")
    st.dataframe(run["scores"].style.format("{:.4f}"), width="stretch")
    st.caption(f"Trained on {run['n_train']:,} flows, tested on {len(run['y_test']):,}. "
               "SVM trains on at most 50,000 flows to save time.")

    st.header("Results by traffic type")
    name = st.selectbox("Model", run["scores"].index)
    classes = [readable(c) for c in run["encoder"].classes_]
    ids = list(range(len(classes)))
    y_true, y_pred = run["y_test"], run["predictions"][name]
    p, r, f, n = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, zero_division=0)
    st.dataframe(pd.DataFrame({"Type": classes, "Precision": p, "Recall": r,
                               "F1-score": f, "Test flows": n})
                 .sort_values("Test flows", ascending=False)
                 .style.format({"Precision": "{:.2f}", "Recall": "{:.2f}",
                                "F1-score": "{:.2f}", "Test flows": "{:,}"}),
                 width="stretch", hide_index=True)

    cm = confusion_matrix(y_true, y_pred, labels=ids, normalize="true")
    cells = pd.DataFrame([{"Actual": classes[i], "Predicted": classes[j],
                           "Share": cm[i, j]} for i in ids for j in ids])
    base = alt.Chart(cells).encode(
        x=alt.X("Predicted:N", sort=classes, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("Actual:N", sort=classes))
    show(base.mark_rect().encode(color=alt.Color(
            "Share:Q", legend=None, scale=alt.Scale(domain=[0, 1], range=["#E6EDF0", ACCENT])))
         + base.mark_text(fontSize=13).encode(
            text=alt.Text("Share:Q", format=".0%"),
            color=alt.condition("datum.Share > 0.5", alt.value("white"), alt.value(QUIET))),
         44 * len(classes) + 110)
    st.caption("Each row shows how flows of one type were labelled. "
               "The diagonal is the share labelled correctly.")

    model = run["models"][name]
    if hasattr(model, "feature_importances_"):
        st.header(f"What {name} looks at most")
        top = pd.DataFrame({"Feature": run["features"],
                            "Importance": model.feature_importances_}).nlargest(12, "Importance")
        bars(top, "Importance", "Feature", alt.value(ACCENT), ".3f", 360,
             alt.Scale(domain=[0, float(top["Importance"].max() * 1.12)]))


def check():
    st.title("Check a flow")
    st.write("Pick a connection from the test data and see how a model labels it.")
    run = need_run()
    classes = run["encoder"].classes_
    present = np.unique(run["y_test"])

    left, right = st.columns(2)
    name = left.selectbox("Model", run["scores"].index)
    kind = right.selectbox("Traffic type", ["Any"] + [readable(classes[i]) for i in present])
    pool = np.arange(len(run["y_test"])) if kind == "Any" else np.flatnonzero(
        [readable(classes[y]) == kind for y in run["y_test"]])
    again = st.button("Pick another flow", type="primary")
    if again or st.session_state.get("flow") not in pool:
        st.session_state.flow = int(np.random.choice(pool))
    i = st.session_state.flow

    model = run["models"][name]
    raw = run["scaler"].inverse_transform(run["X_test"][i:i + 1])[0]
    guide = next((run["models"][m] for m in run["scores"].index
                  if hasattr(run["models"][m], "feature_importances_")), None)
    order = np.argsort(guide.feature_importances_)[::-1][:8] if guide is not None else range(8)

    verdict, detail = st.columns([2, 3], gap="large")
    edited = raw.copy()
    changed = False
    with st.expander("Change this flow's values"):
        st.write("Edit a value to see if the label changes. "
                 "These are the features that matter most.")
        grid = st.columns(2)
        for k, j in enumerate(order):
            value = grid[k % 2].number_input(run["features"][j], value=float(raw[j]),
                                             format="%.2f", key=f"value-{i}-{j}")
            if abs(value - float(raw[j])) > 0.005:
                edited[j], changed = value, True

    X = run["scaler"].transform(edited.reshape(1, -1)) if changed else run["X_test"][i:i + 1]
    label = classes[int(model.predict(X)[0])]
    attack = bool(is_attack([label])[0])
    proba = model.predict_proba(X)[0]
    truth = classes[run["y_test"][i]]
    title = ("Normal traffic" if not attack else
             "Attack" if readable(label) == "Attack" else f"Attack: {label}")
    with verdict:
        note = ("You changed this flow, so there is no known answer." if changed else
                f"Correct. The actual type is {readable(truth)}." if label == truth else
                f"Incorrect. The actual type is {readable(truth)}.")
        st.html(f'<div class="verdict" style="background:{ATTACK if attack else ACCENT}">'
                f'<strong>{title}</strong>'
                f'<span>{proba.max():.1%} confidence</span></div>')
        st.write(note)
    with detail:
        table = pd.DataFrame({"Type": [readable(classes[c]) for c in model.classes_],
                              "Probability": proba,
                              "attack": is_attack(classes[model.classes_])}
                             ).sort_values("Probability", ascending=False)
        bars(table, "Probability", "Type",
             alt.condition("datum.attack", alt.value(ATTACK), alt.value(NORMAL)),
             ".1%", 30 * len(table) + 20, alt.Scale(domain=[0, 1.15]))


def about():
    st.title("About")
    st.markdown("""
A university project by Ahmed Nasser Zakaria that applies machine learning to
network security. It works on recorded traffic and does not monitor a live network.

## Models

| Model | How it works |
|---|---|
| Logistic Regression | Draws straight boundaries between traffic types |
| Decision Tree | Follows a series of yes or no questions |
| Random Forest | Combines the votes of 100 trees |
| SVM | Finds the widest gap between traffic types |
| XGBoost | Builds trees one by one, each fixing earlier mistakes |

## Scores

| Score | Question it answers |
|---|---|
| Accuracy | How many labels were correct? |
| Precision | When it names an attack, how often is it right? |
| Recall | How many of the real attacks did it find? |
| F1-score | How good are precision and recall together? |

## Data

[CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html), from the Canadian
Institute for Cybersecurity.
""")


PAGES = {
    "overview": st.Page(overview, title="Overview", default=True),
    "data": st.Page(data, title="Data"),
    "train": st.Page(train, title="Train"),
    "check": st.Page(check, title="Check a flow"),
    "about": st.Page(about, title="About"),
}
st.navigation(list(PAGES.values()), position="top").run()
