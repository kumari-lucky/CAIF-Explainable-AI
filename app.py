import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="CAIF | Explainable ML", page_icon="🧠", layout="wide")
st.title("🧠 CAIF — Causal-Aware Interpretability Framework")
st.caption("Prototype: feature importance • perturbation analysis • pattern explorer • explanation stability")

@st.cache_data
def make_data(n=1400, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 66, n)
    income = np.clip(rng.normal(65000, 24000, n), 12000, 180000)
    credit_score = np.clip(rng.normal(680, 65, n), 420, 850)
    debt_ratio = np.clip(rng.beta(2, 5, n) * 0.9, 0.02, 0.95)
    employment_years = np.clip(rng.gamma(2.2, 3, n), 0, 35)
    loan_amount = np.clip(rng.normal(18000, 9000, n), 1000, 80000)
    noise = rng.normal(0, 0.8, n)
    logit = (credit_score-650)/85 + (income-60000)/55000 - debt_ratio*3.2 + employment_years/13 - loan_amount/50000 + noise
    approved = (logit > 0.05).astype(int)
    X = pd.DataFrame({"Age": age, "Annual income ($)": income, "Credit score": credit_score,
                     "Debt-to-income ratio": debt_ratio, "Employment years": employment_years,
                     "Requested loan ($)": loan_amount})
    return X, pd.Series(approved, name="Approval")

X, y = make_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
@st.cache_resource
def train():
    m = RandomForestClassifier(n_estimators=180, max_depth=7, min_samples_leaf=4, random_state=42)
    m.fit(X_train, y_train)
    return m
model = train()
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
features = X.columns.tolist()

tabs = st.tabs(["Dashboard", "Explain a case", "Faithfulness tests", "Pattern explorer", "About CAIF"])
with tabs[0]:
    c1,c2,c3 = st.columns(3)
    c1.metric("Model accuracy", f"{acc:.1%}")
    c2.metric("Test samples", f"{len(X_test):,}")
    c3.metric("Features analyzed", len(features))
    st.subheader("Global feature importance")
    imp = pd.Series(model.feature_importances_, index=features).sort_values()
    fig, ax = plt.subplots(figsize=(8,4))
    imp.plot(kind="barh", ax=ax)
    ax.set_xlabel("Relative importance")
    ax.set_title("Random Forest feature importance")
    st.pyplot(fig, clear_figure=True)
    st.info("Importance measures model reliance in this fitted model. It is not a causal proof.")

with tabs[1]:
    st.subheader("Create a sample and explain the prediction")
    with st.form("sample"):
        a,b,c = st.columns(3)
        age = a.slider("Age", 21, 65, 32)
        income = b.slider("Annual income ($)", 12000, 180000, 65000, step=1000)
        credit = c.slider("Credit score", 420, 850, 690)
        d,e,f = st.columns(3)
        debt = d.slider("Debt-to-income ratio", 0.02, 0.95, 0.28, step=0.01)
        employment = e.slider("Employment years", 0.0, 35.0, 5.0, step=0.5)
        loan = f.slider("Requested loan ($)", 1000, 80000, 18000, step=1000)
        submitted = st.form_submit_button("Analyze prediction")
    if submitted:
        sample = pd.DataFrame([[age,income,credit,debt,employment,loan]], columns=features)
        probs = model.predict_proba(sample)[0]
        outcome = model.predict(sample)[0]
        st.metric("Predicted outcome", "Approved" if outcome else "Not approved", f"{probs[1]:.1%} approval probability")
        # per-case local perturbation: set each feature to training median and observe probability delta
        base = probs[1]
        impacts = []
        med = X_train.median(numeric_only=True)
        for feature in features:
            altered = sample.copy()
            altered[feature] = med[feature]
            p = model.predict_proba(altered)[0][1]
            impacts.append((feature, base-p, p))
        local = pd.DataFrame(impacts, columns=["Feature","Probability change (original - median substituted)","After substitution"])
        local["Abs change"] = local["Probability change (original - median substituted)"].abs()
        local = local.sort_values("Abs change", ascending=False)
        st.write("**Local sensitivity** — replacing one input with its training median and observing probability change:")
        st.dataframe(local.drop(columns=["Abs change"]).style.format({"Probability change (original - median substituted)": "{:+.3f}", "After substitution":"{:.3f}"}), use_container_width=True)
        fig, ax = plt.subplots(figsize=(8,3.6))
        ax.barh(local["Feature"], local["Probability change (original - median substituted)"])
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Change in approval probability")
        ax.set_title("One-feature perturbation sensitivity")
        st.pyplot(fig, clear_figure=True)
        st.caption("Median substitution is a perturbation experiment, not a real-world intervention or causal estimate.")

with tabs[2]:
    st.subheader("Faithfulness-first evaluation")
    st.write("For each test example, replace one feature with its training median and measure the probability change. Larger changes indicate stronger sensitivity under this test.")
    sample_idx = st.slider("Test row index", 0, len(X_test)-1, 0)
    row = X_test.iloc[[sample_idx]].copy()
    original_p = model.predict_proba(row)[0][1]
    results=[]
    median = X_train.median(numeric_only=True)
    for feat in features:
        changed = row.copy()
        changed[feat] = median[feat]
        p2 = model.predict_proba(changed)[0][1]
        results.append({"Feature":feat, "Original probability":original_p, "Perturbed probability":p2, "Absolute change":abs(original_p-p2)})
    df = pd.DataFrame(results).sort_values("Absolute change", ascending=False)
    st.metric("Original predicted approval probability", f"{original_p:.2%}")
    st.dataframe(df.style.format({"Original probability":"{:.3f}","Perturbed probability":"{:.3f}","Absolute change":"{:.3f}"}), use_container_width=True)
    top = df.iloc[0]
    st.success(f"Most sensitive feature for this test case: **{top['Feature']}** (probability changed by {top['Absolute change']:.3f}).")
    st.markdown("**Metric used:** absolute change in model probability after one-feature median substitution.")

with tabs[3]:
    st.subheader("Interpretable pattern explorer")
    st.write("This lightweight prototype groups the strongest global features into a compact candidate pattern. It is a demonstration of automated pattern surfacing—not neural-network circuit discovery.")
    ranked = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    topn = st.slider("Number of features in candidate pattern", 2, len(features), 3)
    chosen = ranked.head(topn)
    st.write("**Candidate pattern (highest-ranked model features):**")
    st.write(" → ".join(chosen.index.tolist()))
    st.bar_chart(chosen)
    st.caption("A true mechanistic circuit analysis would require activation-level access to a neural model; this tab approximates the circuit-library concept using tabular ML features.")

with tabs[4]:
    st.subheader("How this prototype maps to the CAIF proposal")
    st.markdown("""
    - **CFE (Causal Feature Extraction):** median-substitution sensitivity checks which input features the model relies on.
    - **ACS (Automated Circuit Synthesis):** ranks feature patterns into candidate interpretable groups.
    - **F²E (Faithfulness-First Evaluation):** perturbation-based probability change gives a simple measurable faithfulness proxy.
    - **HAED (Human-Aligned Explanation Dashboard):** charts, tables, prediction probability, and plain-language summaries.
    """)
    st.warning("Scope: this is a tabular-model prototype. It does not inspect transformer internal activations, prove causal mechanisms, or claim validated circuit discovery.")

st.sidebar.title("CAIF Prototype")
st.sidebar.write("Synthetic loan approval classification demo")
st.sidebar.markdown("Built with Streamlit + scikit-learn.")
st.sidebar.caption("Data is generated locally on startup.")
