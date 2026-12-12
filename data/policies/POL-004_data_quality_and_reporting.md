# POL-004 Data Quality and Operational Reporting Standard

Synthetic document for Northbridge Valley NHS Foundation Trust (fictional). Not real NHS guidance.

## Data warehouse loads

The operational data warehouse loads source systems nightly. The Bronze layer lands raw extracts, the Silver layer holds cleansed and conformed data, and the Gold layer holds reporting models.

## Data quality checks

Every load runs completeness, validity and timeliness checks. A load is marked failed if completeness falls below 98% for any mandatory field.

## Reconciliation

New pipelines run in parallel with the legacy warehouse for at least two full reporting cycles. Outputs must reconcile within 0.5% before the legacy feed is decommissioned.

## Ownership

Each data domain has a named data owner and a data steward. The data owner approves changes to KPI definitions.
