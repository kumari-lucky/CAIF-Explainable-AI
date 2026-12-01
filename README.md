# CAIF — Causal-Aware Interpretability Framework (Prototype)

A runnable ML prototype demonstrating explainability ideas inspired by the CAIF proposal.

## Features
- Synthetic loan approval dataset generated locally
- Random Forest classifier and test accuracy
- Global feature importance
- Single prediction interface
- One-feature median-substitution perturbation analysis
- Faithfulness sensitivity test
- Candidate feature-pattern explorer
- Explanation of prototype limitations

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Important scope note
This is a prototype using a tabular Random Forest, not transformer mechanistic interpretability. Median substitution is a sensitivity test and is not proof of real-world causality. The candidate pattern explorer is a feature-pattern approximation, not neural circuit discovery.

## Proposed CAIF mapping
- CFE: input-feature perturbation/sensitivity
- ACS: top feature-pattern exploration
- F²E: probability-change metric
- HAED: dashboard with charts and plain-language outputs
