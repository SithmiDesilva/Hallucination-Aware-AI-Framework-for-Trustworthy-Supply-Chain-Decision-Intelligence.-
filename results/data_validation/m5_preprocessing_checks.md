| rule_type | rule | result | evidence |
|---|---|---|---|
| Do | Use sales_train_evaluation.csv only | PASS | 30,490 series x 1,941 days (d_1..d_1941); sales_train_validation.csv is not read anywhere in the pipeline |
| Do | Keys come from the file's own item_id, dept_id, cat_id, store_id, state_id; IDs unique and correctly formatted | PASS | 30,490 unique ids; 7 departments, 10 stores, 3,049 items, 3 states, 3 categories |
| Do | Sales are non-negative integers | PASS | integer columns, minimum 0, maximum 763 |
| Do | Parse the calendar dates and map d_1-d_1941 to dates (wday: Saturday = 1) | PASS | d_1..d_1941 map to consecutive days 2011-01-29 to 2016-05-22; wday 1 = Saturday (2011-01-29) |
| Do | Fill missing event names with "None" | PASS | 1,807 of 1,969 calendar days had no event_name_1; the processed table has no missing event fields (91.9% of rows are "None") |
| Do | Use wm_yr_wk as the week key so sales join correctly with prices | PASS | 684,362 (store, item, week) price rows matched on wm_yr_wk, 0 unmatched; every kept day has a price |
| Do | Select 300 items (100 per category, fixed seed) and keep them in all 10 stores | PASS | seed 42: 300 items ({'FOODS': 100, 'HOBBIES': 100, 'HOUSEHOLD': 100}) x 10 stores = 3,000 series |
| Do | Remove days before each item's first price record (not yet on sale) | PASS | 1,047,466 of 5,823,000 series-days removed (18.0%); 1,845 of 3,000 series launched after the first week |
| Do | Simulate stock with the reorder-point policy (Equations 1-3) | PASS | 4,691,534 simulated series-days (service level 0.95, lead time 7, review 7, 28-day window) |
| Don't | Split the id string on "_" | PASS | splitting would give 3 departments, 4 stores and 824 items instead of 7, 10 and 3,049; the pipeline never splits it |
| Don't | Cap outliers | PASS | maximum daily sales is 763 in the file and 306 in the processed sample (the raw sample maximum is 306); the processed total equals the raw total |
| Don't | Cap prices | PASS | processed prices equal the raw prices; range 0.01 to 107.32 |
| Don't | Use sales_train_validation.csv (the evaluation file already contains it) | PASS | scanned 29 source files: none reads it; the loader, simulation, cards and dataset-wide questions use the evaluation file (its first 1,913 days where the training period is meant) |
| Don't | Use ISO week numbers; compare wday with a Monday-based weekday | PASS | weeks are wm_yr_wk: 277 complete Saturday-Friday weeks; wday is validated against Saturday = 1 |
| Don't | Build forecasting features such as rolling means or lags | PASS | processed columns: item_id, dept_id, cat_id, store_id, state_id, d, units, date, wm_yr_wk, weekday, event_name_1, event_type_1, event_name_2, event_type_2, snap, sell_price; the simulation computes its trailing mean and standard deviation inside the reorder-point policy only |
