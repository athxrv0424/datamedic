# DataMedic
An interactive local workbench for performance-aware tabular classification diagnosis.

The redesigned dashboard includes an intervention lab with paired bootstrap uncertainty intervals, class balance and confusion-matrix charts, feature quality profiles, exploratory partition shift, and a filterable row review queue. Switch between breast cancer and wine demos or upload a CSV. Download JSON reports and CSV intervention/review results directly from the dashboard. Results are cached by dataset and settings; changed inputs hide stale results until rerun.

Open the running dashboard at **http://127.0.0.1:8501**. This address works on the machine running DataMedic; it is not a public deployment.

Generate a report without the UI:

```sh
python export_report.py
python export_report.py --demo wine --model forest --output outputs/wine-report.json
python export_report.py --csv your-data.csv --target label --output outputs/my-report.json
```

A generated demo report is available at [`outputs/demo-report.json`](outputs/demo-report.json). Row-review indices refer to zero-based positions in the prepared dataset, after dropping missing targets. They are not original CSV line numbers.

## Run
Python 3.11 or 3.12 recommended. Create a virtual environment, then:

```sh
pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1
pytest -q
python benchmark.py
```

The app includes a public scikit-learn breast cancer dataset for demonstration only, not clinical use. Upload a CSV and select its classification target. No data is sent to external APIs. Docker: `docker build -t datamedic .` then `docker run --rm -p 127.0.0.1:8501:8501 datamedic`.

## Method
Exact feature hashes group duplicate records before splitting. Preprocessing fits training only. Out-of-fold probabilities flag suspect labels on deduplicated training data. Isolation Forest flags a fixed 5% of unique training rows (not an estimated prevalence). Compare independent interventions on a shared validation set using macro F1. Filtering interventions use a deduplicated control. Missingness intervention compares mean vs median numeric imputation; categorical missingness is constant-imputed. Drift is exploratory KS comparison, not a deployment drift detector. Positive deltas are validation evidence, not causal attribution; negative deltas are retained. Confidence intervals use 150 paired, class-stratified bootstrap resamples of validation rows with fixed fitted models. They do not capture training variability or adjust for multiple intervention comparisons. No source dataset is modified. High-cardinality columns are rejected. No final independent test set is used by the interactive tool; reserve one before choosing interventions for publication.

## Wine CSV uploads

For the headerless UCI Wine classification file, clear **First row contains column names** and select **Column 1** as the target. If your file has headers, select the class label column. For a Wine Quality CSV, select **quality**. The uploader detects delimiters such as commas and semicolons. Classification requires at least 100 labeled rows, 2–20 classes, and 12 rows per class.

## Research extension
Benchmark multiple datasets, corruption types and seeds; keep clean held-out labels; compare severity ranking with measured impact ranking; use an untouched external test set to validate selected interventions. Report confidence intervals, interaction effects, false flags and runtime. Existing tools such as Cleanlab and data profiling libraries are relevant baselines. Novelty is a hypothesis, not a verified literature gap.

## Limitations
Single-user local app, no authentication, no persistence, no production SLA. Group split is not stratified and rejects insufficient class coverage. Suspected labels and anomalies can be legitimate rare cases. No automated label replacement. No regression, temporal split, or external deployment drift support. Benchmark currently covers label noise only. Dependency ranges are not a reproducible lockfile. Do not expose publicly without authentication and resource isolation.

## Verification

`python -m pytest -q` covers report arithmetic, invalid inputs, missing and categorical features, confusion-matrix counts, serializable review findings, bootstrap bounds, initial dashboard rendering, and stale-report invalidation. Python 3.11 or 3.12 is recommended; the installed macOS Python 3.9 stack can emit NumPy/scikit-learn numerical runtime warnings even when the checks pass.
