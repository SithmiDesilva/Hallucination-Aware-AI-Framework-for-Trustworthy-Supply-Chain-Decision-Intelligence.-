# Legacy M5 notebooks (NOT used by the pipeline)

Kept for reference only. They break the M5 preprocessing rules the project follows (see `data/README.md`):
they read `sales_train_validation.csv`, split the `id` string on `_`, and cap outliers. The pipeline lives in `src/data/`.
