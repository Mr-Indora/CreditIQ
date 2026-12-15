# Repository audit

Scope: development at bce5cf0718a9996bdb54e6c9294faf88fcb007a2. Static source review; reproduction descriptions below are code-path observations until executed. See GAP_REGISTER.csv for locations, causes, impact and acceptance criteria.

## Findings by area

- Architecture/HLD/LLD: staged Python pipeline, FastAPI and Streamlit share RiskEngine; no independent readiness boundary or lifecycle approval (API01, MLOPS01).
- Data engineering and SQL: applicant merges use one-to-one validation; orphan checks use NULL-sensitive NOT IN (DATA01). Exploratory queries omit feature-query time filters (DATA02). Snapshot availability cannot be proved from relative dates (DATA03).
- Features and leakage: fitted selectors and encoders live inside sklearn pipelines; ID, target and configured gender excluded. Feature discovery otherwise accepts arbitrary columns; source availability is not a verified contract (API04, DATA03).
- Statistics: Holm and BH implemented; sparse chi-square cells and multiple exploratory choices need review; median bootstrap has unbounded cost relative to configured sample (STAT01).
- ML validation: stratified fit/calibration/test split; CV selection on development including calibration rows, so calibration is not independent of model selection. Holdout threshold table uses test quantiles (ML01–02). Historical holdout is already known.
- Credit risk: illustrative bands and LGD assumptions; historical target is repayment difficulty, not validated default probability. No automated lending decisions. Governance approval is absent (GOV01).
- API and dashboard: shared scoring engine but API has no auth, bounded body or real readiness; dashboard renders locally from the same engine (API01–04, SEC01–03).
- MLOps/deployment: checkpoints and CV cache lack fingerprints; model files are pickle based; CI lacks service/container gates (MLOPS01–02, OPS01).
- Performance/testing: recorded stage times do not measure API load or peak memory. Baseline has 36 tests reported from Kaggle; most integration tests run synthetic data (PERF01). Docker and live service behavior require separate execution.
- Documentation: generated model cards label the holdout untouched despite historical exposure; provenance and approval must be explicit.

Reproduction of the historical run is not a new independent verification. See BASELINE_SCORECARD.json.
