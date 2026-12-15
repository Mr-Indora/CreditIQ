# Architecture audit

```mermaid
flowchart LR
  CSV[Untrusted CSVs] --> V[Validation and Parquet]
  V --> Q[DuckDB aggregates]
  Q --> F[Feature table]
  F --> T[Training and calibration]
  T --> B[Model bundle]
  B --> R[RiskEngine]
  API[FastAPI] --> R
  UI[Streamlit] --> R
  R --> M[Monitoring and reports]
```

The filesystem is the current boundary for checkpoints, artifacts and reports. The API previously treated a file as a ready model and loaded pickle without a required trusted signature. The dashboard and API share scoring code but use different input paths. Local artifacts and generated reports are not proof of deployment readiness. The gap register defines changes and evidence required at each boundary.
