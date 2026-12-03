# BDM customer retention analysis

Analysis notebook and supporting files for an IIT Madras BDM secondary-data project.

**[Open the executed analysis notebook](notebooks/churn_analysis.ipynb)**

The notebook includes executed outputs. GitHub renders them without installing software.
Download or clone the complete repository to rerun the cells; the notebook also reads
the supplied CSV, result tables, figures and fitted models.

## Data and scope

The source is Arif Miah's [Customer Churn Prediction Business Dataset on Kaggle](https://www.kaggle.com/datasets/miadul/customer-churn-prediction-business-dataset),
version 1: 10,000 synthetic customer records and 32 fields. The publisher identifies
rule-based labels with probabilistic noise and declares an Apache 2.0 data license.
The original CSV is retained unchanged, with source attribution and integrity metadata.
See [the data license](LICENSE_DATA.txt) and [source metadata](data/raw/source_metadata.json).

CSV SHA-256: `ab66147e66ca89c38a2a010c51d596e30ea06eb8b6819a5289b5468f027ebd03`.

CloudPulse is the business case used in the project; the dataset is not a verified
company extract. The results describe synthetic customer snapshots and do not establish
future cancellation performance, causal retention effects or demonstrated savings.

## Reproduce the notebook

Use Python 3.12. From the cloned repository:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/build_independent_notebook.py
.\.venv\Scripts\python.exe -m pytest -q
```

The last notebook run completed all 10 code cells without errors. The setup cell's
`REBUILD=False` checks the supplied evidence and recomputes sample predictions. To refit
both models from the original CSV, set it to `True`, or run:

```powershell
.\.venv\Scripts\python.exe -m src.independent_analysis
```

On macOS/Linux, use `python3.12 -m venv .venv` and the interpreter at `.venv/bin/python`.
For Colab, clone this repository into the runtime, install the pinned dependencies in
a compatible Python environment, and run the notebook with the repository as the
working directory. Opening the GitHub notebook alone does not download its companion files.

Only load the supplied joblib artifacts if you trust this repository. The model files
are tied to the pinned scikit-learn version. A refit can regenerate the artifacts.

## Methods and saved results

- Disjoint stratified training/validation/test customer sets: 6,000 / 2,000 / 2,000.
- Logistic Regression and Random Forest, selected using validation average precision.
- Training-only preprocessing and cross-validation; calibrated probability versions.
- Validation F2 threshold, frozen before the test evaluation.
- Welch and chi-square tests, descriptive comparisons, risk bands and review capacity.

Random Forest test results are ROC-AUC 0.808, AP 0.327, precision 25.3% and recall 84.3%.
Reviewing the highest-scoring 200 test accounts identifies 66 of 204 positive labels.
These are retrospective label counts, not measured retention gains.

`src/` contains model fitting and scoring code. `outputs/independent/` contains recorded
choices, tables, figures, scores and models. The source audit and tests are included.
The notebook's figures are Python analytical plots; the separate final report uses
Excel captures. Excel workbook authoring and report typesetting are outside this repository.

## Attribution and assistance

The dataset publisher supplies the data. Analysis code and outputs were prepared for
this project. AI tools assisted code development, analysis and drafting; the student
is responsible for checking and explaining the submitted work.

The final report PDF, classmates' examples, earlier drafts, local environment and
temporary authoring files are not published here. This repository supports validation
of the analysis and does not contain the report submission.
