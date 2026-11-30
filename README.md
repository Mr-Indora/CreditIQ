# CreditIQ — Credit Risk Intelligence & Decision Support Platform

**End-to-End Data Science | Business Analytics | SQL Engineering | Explainable Machine Learning**

CreditIQ is an end-to-end applied data science and analytics platform designed to transform complex, multi-table financial data into actionable credit-risk insights, explainable predictions, portfolio analytics, and human-centered lending decision support.

The project demonstrates a complete data science lifecycle, covering relational data engineering, data cleaning, exploratory data analysis, statistical analysis, feature engineering, machine learning, model evaluation, explainability, business intelligence, API development, and automated testing.

---

## 1. Project at a Glance

| Metric | Result |
|---|---:|
| Labeled applicant records | 307,511 |
| Model input features | 179 |
| Relational dataset tables | 8 |
| Predictive models evaluated | 4 |
| Baseline models | 1 |
| Independent holdout samples | 61,503 |
| Selected model | LightGBM |
| ROC-AUC | 0.7823 |
| PR-AUC | 0.2778 |
| KS Statistic | 0.4266 |
| Brier Score | 0.0661 |
| Top-decile lift | 3.70× |
| Positive cases captured in top two risk deciles | 56.33% |
| Automated pytest tests in the initial smoke-test suite | 36 |

The reported model results are documented in the project’s model card and business findings report. The initial synthetic-data smoke test is distinct from the subsequent documented Home Credit dataset evaluation.

---

## 2. Business Problem

Financial institutions must assess credit risk while balancing lending opportunities, potential repayment difficulties, operational efficiency, and responsible decision-making.

Traditional rule-based approaches may struggle to incorporate information distributed across multiple financial and historical data sources.

CreditIQ addresses this problem by developing an analytical and predictive framework that supports:

- Estimation of applicant-level repayment risk.
- Customer risk segmentation.
- Identification of applicants requiring additional human review.
- Explainable model predictions.
- Portfolio-level risk analysis.
- Scenario-based Expected Credit Loss estimation.
- Model fairness assessment and data drift analysis.
- Data-driven lending decision support.

CreditIQ is an independent portfolio project and is intended to support, not replace, human lending decisions.

---

## 3. Dataset

**Source:** Home Credit Default Risk — Kaggle

https://www.kaggle.com/competitions/home-credit-default-risk/data

The project uses relational financial data containing applicant information, credit bureau records, previous applications, installment payments, and historical credit activity.

| Dataset table | Description |
|---|---|
| application_train | Labeled applicant information |
| application_test | Unlabeled applicant information |
| bureau | External credit history |
| bureau_balance | Monthly credit bureau balances |
| previous_application | Previous loan applications |
| POS_CASH_balance | Historical point-of-sale and cash loan balances |
| installments_payments | Historical installment payments |
| credit_card_balance | Historical credit card balances |

The labeled dataset contains 307,511 applicants.

The target variable represents the competition's historical repayment-difficulty label and should not be interpreted as a universal or independently verified loan-default definition.

The unlabeled application test dataset is not used for model performance evaluation.

---

## 4. System Architecture

```text
Home Credit Dataset
        |
        v
Data Ingestion & Validation
        |
        v
DuckDB SQL & Parquet Processing
        |
        v
Data Cleaning & Relational Aggregation
        |
        v
Exploratory Data Analysis & Statistics
        |
        v
Feature Engineering & Leakage Audit
        |
        v
Applicant-Level Feature Table
        |
        v
Development / Calibration / Holdout Split
        |
        v
Cross-Validation & Model Comparison
        |
        v
Model Selection & Calibration Evaluation
        |
        v
Risk Scoring & SHAP Explainability
        |
        +---------------------------+
        |                           |
        v                           v
Portfolio Analytics           Risk Engine
Fairness Assessment           Expected Credit Loss
Drift Analysis                Risk Segmentation
        |                           |
        +-------------+-------------+
                      |
                      v
             FastAPI Prediction API
                      |
                      v
             Streamlit Dashboard
                      |
                      v
              Human Decision Support
```

---

## 5. Technical Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Engineering | DuckDB, Parquet, Pandas, NumPy |
| Statistical Analysis | SciPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Explainable AI | SHAP |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Business Analytics | Portfolio KPIs, Risk Segmentation, Lift Analysis |
| Backend | FastAPI, Pydantic |
| Dashboard | Streamlit |
| Testing | pytest |
| CI | GitHub Actions |
| Development | Google Colab, Git, GitHub |
| Model Persistence | Joblib |

---

## 6. Data Engineering and SQL

CreditIQ implements a relational data-processing pipeline using DuckDB SQL.

Instead of relying solely on a single flat dataset, the pipeline aggregates historical financial information into a consolidated applicant-level feature table.

### Implemented capabilities

- Multi-table relational data processing.
- SQL joins and aggregations.
- Parquet-based data storage.
- Historical credit behavior aggregation.
- Missing-value handling.
- Sentinel-value handling.
- Feature transformation.
- Applicant-level feature construction.
- Automated leakage and temporal consistency checks.

The resulting model input contains 179 features derived from application information and historical financial records.

Data leakage controls use the dataset's relative day-offset conventions to avoid incorporating information occurring after the application date.

These checks improve evaluation integrity but cannot independently establish complete temporal validity.

---

## 7. Exploratory Data Analysis and Statistical Analysis

The analytical workflow is designed to identify meaningful patterns in applicant characteristics, historical credit behavior, and repayment difficulty.

The project includes exploratory and statistical analysis of financial data, missing values, feature distributions, relationships between variables, and repayment-risk patterns.

### Analytical objectives

- Understand applicant and portfolio characteristics.
- Examine target-class imbalance.
- Identify potentially informative financial variables.
- Analyze repayment-difficulty patterns.
- Compare observed outcomes with predicted risk.
- Evaluate risk concentration across applicant segments.
- Support evidence-based model development.

Statistical associations and model feature importance are interpreted as descriptive evidence, not proof of causation.

---

## 8. Machine Learning Methodology

The project evaluates multiple classification algorithms rather than relying on a single predictive model.

### Models evaluated

- Dummy Classifier — baseline
- Logistic Regression
- Random Forest
- XGBoost
- LightGBM

### Dataset splitting

| Dataset partition | Records |
|---|---:|
| Model fitting | 184,506 |
| Calibration and threshold selection | 61,502 |
| Independent holdout testing | 61,503 |
| Total | 307,511 |

Model comparison uses stratified cross-validation, with the documented cross-validation experiments conducted on 120,000 development samples.

The independent holdout dataset is separated from model fitting and threshold selection.

### Evaluation metrics

- ROC-AUC
- Precision-Recall AUC
- Kolmogorov-Smirnov Statistic
- Precision
- Recall
- F1 Score
- Specificity
- Brier Score
- Log Loss
- Risk Deciles
- Lift and Cumulative Capture

Accuracy alone is not used as the primary model-selection criterion because the target classes are imbalanced.

---

## 9. Model Performance

### Independent Holdout Comparison

| Model | ROC-AUC | PR-AUC | KS Statistic |
|---|---:|---:|---:|
| Dummy Classifier | 0.5000 | 0.0807 | 0.0000 |
| Logistic Regression | 0.7647 | 0.2472 | 0.3963 |
| Random Forest | 0.7602 | 0.2405 | 0.3898 |
| XGBoost | 0.7817 | 0.2770 | 0.4275 |
| **LightGBM** | **0.7823** | **0.2778** | **0.4266** |

LightGBM was selected based on the documented model-comparison workflow.

### Selected Model Evaluation

| Evaluation metric | Result |
|---|---:|
| ROC-AUC | 0.7823 |
| PR-AUC | 0.2778 |
| KS Statistic | 0.4266 |
| Brier Score | 0.06606 |
| Log Loss | 0.23829 |
| Precision | 0.2612 |
| Recall | 0.4695 |
| F1 Score | 0.3356 |
| Specificity | 0.883 |
| Decision threshold | 0.1471 |

Probability calibration methods were considered within the evaluation framework. The documented final model configuration retains uncalibrated LightGBM probabilities (`calibration = none`).

The reported metrics reflect the project’s documented holdout evaluation and should not be interpreted as guaranteed performance on future applicants.

---

## 10. Business Analytics and Portfolio Insights

CreditIQ extends beyond predictive modeling by translating model outputs into portfolio-level analytical insights.

### Portfolio Summary

| Business KPI | Holdout result |
|---|---:|
| Total applicants | 61,503 |
| Historical positive cases | 4,965 |
| Observed repayment-difficulty rate | 8.07% |
| Average model-predicted probability | 8.01% |
| High and very-high risk population | 14.09% |
| Top-decile lift | 3.70× |
| Top two deciles cumulative capture | 56.33% |

### Risk Segmentation

Applicants are categorized into four configurable risk bands.

| Risk category | Portfolio distribution |
|---|---:|
| Low Risk | 51.7% |
| Medium Risk | 34.2% |
| High Risk | 10.4% |
| Very High Risk | 3.6% |

The percentages are rounded independently.

### Key Business Findings

**Risk concentration:** The highest-risk 10% of applicants contain approximately 37% of historical positive cases.

**Risk prioritization:** The highest-risk 20% of applicants contain approximately 56.33% of historical positive cases.

**Lift analysis:** The highest-risk decile has an observed positive-label rate approximately 3.70 times the overall holdout rate.

**Operational insight:** Risk-based prioritization may help allocate manual review resources more effectively, subject to appropriate governance and further validation.

These findings describe retrospective model behavior and do not represent measured commercial savings or operational improvements.

---

## 11. Explainable Machine Learning

CreditIQ integrates SHAP to improve the interpretability of machine learning predictions.

### Global Explainability

Identifies which features contribute most strongly to model behavior across the evaluated population.

Examples of influential features documented in the analysis include:

- External credit scores.
- Previous payment characteristics.
- Credit-to-annuity ratio.
- Employment duration.
- Late payment ratio.
- Historical debt-to-credit ratio.

### Local Explainability

Provides applicant-level feature contributions to explain individual model predictions.

SHAP explanations describe model behavior and should not be interpreted as causal explanations or legally validated reasons for adverse lending decisions.

---

## 12. Expected Credit Loss Scenario Engine

The project implements an illustrative Expected Credit Loss framework:

```text
ECL = PD × LGD × EAD
```

Where:

- PD — estimated Probability of Default.
- LGD — assumed Loss Given Default.
- EAD — Exposure at Default.

The engine evaluates alternative loss scenarios using assumed LGD values of 25%, 45%, and 65%.

This allows users to investigate how changes in loss assumptions influence estimated portfolio exposure.

The calculations are illustrative scenario analyses, not realized financial losses or IFRS 9-compliant accounting estimates.

---

## 13. Fairness and Model Governance

CreditIQ includes analytical components for responsible model assessment.

### Fairness Assessment

- Group-level model evaluation.
- Sensitive-attribute handling.
- Descriptive fairness analysis.
- Documentation of model limitations.

The gender attribute is excluded from model training inputs and retained for fairness assessment. Age is retained as a configurable model input.

Fairness metrics do not establish legal compliance or prove the absence of discrimination.

### Data Drift Monitoring

The project includes Population Stability Index (PSI)-based analysis to compare feature distributions between reference and supplied comparison datasets.

This supports identification of potential distribution changes.

The monitoring component is an analytical implementation rather than an active production monitoring service.

---

## 14. Interactive Dashboard

The Streamlit dashboard provides an interface for exploring model predictions and portfolio-level insights.

### Dashboard capabilities

- Applicant risk assessment.
- Predicted repayment-risk probability.
- Risk-band classification.
- Model explanations.
- Portfolio analytics.
- Risk distribution.
- Expected loss scenarios.
- Fairness and drift analysis.

The dashboard is intended to demonstrate how analytical and predictive outputs can be converted into accessible decision-support information.

---

## 15. FastAPI Prediction Service

CreditIQ exposes model predictions through a FastAPI backend.

The application architecture separates data processing, model logic, risk evaluation, and presentation layers.

The prediction workflow includes:

- Input validation.
- Feature preparation.
- Model prediction.
- Risk-band assignment.
- SHAP-based explanations.
- Illustrative expected loss calculation.

The service demonstrates how trained machine learning models can be integrated into application-oriented workflows.

---

## 16. Testing and Reproducibility

The project includes automated pytest tests and GitHub Actions CI configuration.

The initial synthetic-schema smoke test covered the pipeline and a suite of 36 automated tests.

Synthetic-data testing is used to validate software behavior and is not a substitute for real-data model evaluation.

Reproducibility is supported through:

- Configurable experiment settings.
- Fixed random seeds.
- Reusable Python modules.
- Separate development and holdout datasets.
- Model artifacts and manifests.
- Colab execution checkpoints.
- Automated report generation.
- Documented methodological limitations.

---

## 17. Repository Structure

```text
CreditIQ/
|
|-- notebooks/          # Colab execution and analytical workflows
|-- src/creditiq/       # Reusable data science and ML modules
|-- sql/                # SQL feature engineering
|-- api/                # FastAPI backend
|-- dashboard/          # Streamlit application
|-- configs/            # Experiment configuration
|-- tests/              # Automated pytest tests
|-- docs/               # Technical and business documentation
|-- data/               # Dataset organization
|-- artifacts/          # Generated model artifacts
|-- exports/            # Portable project bundles
|-- logs/               # Execution logs
|-- tools/              # Supporting utilities
|
|-- README.md
```

---

## 18. Getting Started

### Run Using Google Colab

1. Download the project repository and prepare `CreditIQ.zip`.
2. Upload the ZIP file to Google Drive under `MyDrive/`.
3. Accept the Home Credit competition data-access rules on Kaggle.
4. Configure `KAGGLE_USERNAME` and `KAGGLE_KEY` through Colab Secrets, or manually provide the dataset CSV files in `MyDrive/CreditIQ/data/raw/`.
5. Open the master execution notebook:

```text
notebooks/00_COLAB_MASTER_RUN.ipynb
```

6. Select **Run All** to execute the analytical and modeling workflow.

The master notebook supports data processing, model evaluation, testing, documentation generation, API and dashboard execution, and export of generated artifacts.

### Command-Line Execution

```bash
python -m creditiq.pipeline --stage all
```

For a synthetic-data smoke test:

```bash
python -m creditiq.pipeline --stage all --synthetic
```

Detailed execution instructions are available in the [Colab Runbook](docs/COLAB_RUNBOOK.md).

---

## 19. Project Documentation and Evidence

| Document | Purpose |
|---|---|
| [Model Card](docs/MODEL_CARD.md) | Model performance, validation methodology and intended use |
| [Business Findings](docs/BUSINESS_FINDINGS.md) | Portfolio analytics, risk concentration and business insights |
| [Limitations](docs/LIMITATIONS.md) | Technical, statistical and operational limitations |
| [Colab Runbook](docs/COLAB_RUNBOOK.md) | Execution and reproducibility instructions |
| [Resume Bullets](docs/RESUME_BULLETS.md) | Documented project achievements |

---

## 20. Skills Demonstrated

This project demonstrates practical exposure to the following professional capabilities:

### Data Science

- Statistical analysis
- Exploratory data analysis
- Feature engineering
- Classification modeling
- Model comparison and evaluation
- Probability calibration assessment
- Explainable machine learning

### Data Analytics

- SQL-based analytical processing
- Data cleaning and transformation
- Portfolio KPI analysis
- Risk segmentation
- Business insights
- Data visualization
- Decision-support reporting

### Data Engineering

- Relational data aggregation
- DuckDB SQL
- Parquet processing
- Data validation
- Leakage-aware feature engineering
- Reproducible data pipelines

### Machine Learning Engineering

- Model persistence
- Prediction APIs
- Input validation
- Automated testing
- CI workflows
- Model governance
- Drift analysis

---

## 21. Limitations and Future Improvements

CreditIQ is an independent applied data science project, not a production banking system.

Key limitations include:

- Historical competition-specific target definition.
- No independent out-of-time validation.
- Dependence on relative day-offset conventions.
- Static historical data rather than a live financial data stream.
- Illustrative risk bands and loss assumptions.
- No claim of regulatory compliance.
- Temporary Colab-based hosting.

Potential future improvements include:

- Power BI-based business intelligence reporting.
- Expanded SQL business-analysis workflows.
- Additional statistical validation.
- Production-oriented deployment.
- Live monitoring using newly collected data.
- More comprehensive model governance and fairness evaluation.

---


## 22. Author

**Hemant Saini**

B.Tech — Computer Science & Engineering  
Government Engineering College, Ajmer

BS Data Science & Applications (Online) — In Progress  
Indian Institute of Technology Madras

**Areas of Interest:** Data Science, Data Analytics, Machine Learning, SQL Engineering, Business Intelligence and Applied AI.

- GitHub: https://github.com/Mr-Indora
- LinkedIn: https://www.linkedin.com/in/hemant-saini-b06031354

---

*CreditIQ demonstrates how data engineering, statistical analysis, machine learning and business analytics can be integrated into an explainable, reproducible decision-support workflow.*
