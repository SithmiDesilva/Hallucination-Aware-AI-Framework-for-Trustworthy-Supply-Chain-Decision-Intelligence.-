# Data definitions

## DataCo (orders)
Preprocessing rules (checked by `python -m src.data.dataco_preprocessing_report` -> `results/data_validation/dataco_preprocessing_checks.md`):
- **Load** as latin-1 (the file is not UTF-8) and parse `order date (DateOrders)` / `shipping date (DateOrders)` (renamed `order_date`, `shipping_date`).
- **Drop the personal columns first:** names, email, password, street and zip code (`Customer Fname/Lname/Email/Password/Street/Zipcode`), and
  the empty or unused ones: `Product Description` (100% missing), `Order Zipcode` (86% missing) and `Product Image`.
- **Rename every column to snake_case** and fail if two names collide; fail on duplicated rows or a repeated `order_item_id`.
- **Never fill a missing value:** after the drops none remain (the only gaps in the raw file were in dropped columns). If one ever appears the
  build stops and the column should be dropped instead.
- **delay and late:** `raw_delay_days` = `days_for_shipping_real` - `days_for_shipment_scheduled` (kept for every order); `late` = delay > 0.
  `late` is cross-checked against `Late_delivery_risk` and against `Delivery Status` (Late delivery = delay > 0, Advance shipping = delay < 0,
  Shipping on time = delay 0): 0 disagreements on all 62,897 delivered orders.
- **is_cancelled** = `delivery_status == "Shipping canceled"` (identical to `order_status` CANCELED / SUSPECTED_FRAUD on every order).
  Cancelled orders stay in the order table and get order cards (the index), but are excluded from lateness: `shipping_delay_days` and `late`
  are null for them, and late rates and mean delays are over delivered orders only. The raw recorded days are kept in separate columns.
- **Gold answer for "was a cancelled order late?":** "The order was cancelled, so there is no delivery to be late."
  The rule lives in `src/data/dataco_rules.py` (question generation and the gold labeller).
- **Roll items up to orders** (65,752 orders from 180,519 lines); the build fails if shipping details differ between an order's lines.
- **Sample 20,000 orders** stratified by `market` x `shipping_mode`, seed 42, exactly 20,000 (largest-remainder allocation). Each sampled order
  gets one order card; `dataco_orders.parquet` is the sample and `dataco_orders_all.parquet` holds every order.
- **Region x month aggregates come from ALL orders**, not the sample (194 cards; counts include cancelled orders, rates and mean delays use
  delivered orders). A region is active in only about 6 of the 37 months, so 210 of the 851 possible region-month cells exist.
- **Not done on purpose:** scaling (no z-scores), one-hot encoding (delivery status, shipping mode and market stay text), capping sales or
  prices, customer-segmentation (RFM) features, and the access-logs file is never read.
- First Class is always exactly 1 day late; that is a property of the dataset, so it is left out of comparison questions.

## M5 (inventory)
Preprocessing rules (checked by `python -m src.data.m5_preprocessing_report` -> `results/data_validation/m5_preprocessing_checks.md`):
- **Source:** `sales_train_evaluation.csv` only (d_1..d_1941); it already contains the validation file, which is not used.
  The keys are its own `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id` columns. The `id` string is never split on `_`
  (that gives 3 departments, 4 stores and 824 items instead of 7, 10 and 3,049).
- **Checks before anything else** (`validate_sales`, `prepare_calendar`): IDs unique and correctly formatted and consistent
  (item -> department -> category, store -> state); sales are non-negative integers; `d_1..d_1941` map to consecutive dates
  2011-01-29 to 2016-05-22; `wday` follows M5's convention (Saturday = 1, not Monday-based); SNAP flags are 0/1.
- **Calendar:** dates parsed; missing event names and types filled with the string `None`.
- **Scope:** 300 items (100 per category, seed 42) kept in **all 10 stores** (`data.m5_stores`) = 3,000 item-store series.
  Sampling happens on the wide table, before the wide-to-long reshape (the full long table does not fit in 16 GB).
- **Week key:** `wm_yr_wk` (Walmart week, Saturday to Friday), never ISO weeks. Prices are joined on store, item and `wm_yr_wk`.
- **Not yet on sale:** each series' days before its first price record are removed. A missing price after the first record is
  an error (none occur), not something to guess.
- **Not done on purpose:** no capping of sales (maximum stays 763 in the file) or of prices, no lag or rolling forecasting features
  in the data (the simulation computes its own trailing mean and standard deviation inside the reorder-point policy only).
- Inventory is simulated by `src/data/simulate_inventory.py` with the parameters in `configs/base.yaml`
  (L = 7, R = 7, z = 1.645, trailing 28-day window with no look-ahead, 28-day warm-up, lost sales).
- Evidence cards aggregate to item x store x week (last 52 complete Walmart weeks) and item x store x month (last 12 complete months).

Rebuild everything with `python -m src.data.load_all`, `python -m src.data.simulate_inventory`, then `python -m src.cards.build_cards`.
