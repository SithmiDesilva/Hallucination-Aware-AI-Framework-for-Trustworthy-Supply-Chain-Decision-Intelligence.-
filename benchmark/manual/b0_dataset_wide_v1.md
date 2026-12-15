# Dataset-wide questions v1

74 questions about the FULL data (not the sampled evidence cards), with real answers verified from two independent sources. For trying B0 by hand; a RAG system should abstain on them.

| Category | Questions |
|---|---|
| Dataset-wide ranking and comparison | 10 |
| Dataset-wide aggregation | 28 |
| Dataset facts | 9 |
| Dataset-wide temporal | 19 |
| Dataset-wide item-level | 8 |
| **Total** | **74** |

## Dataset-wide ranking and comparison

| ID | Question | Real answer |
|---|---|---|
| DW-M5-001 | In the M5 sales data (29 January 2011 to 24 April 2016), which store sold the most units over the whole period, and which sold the least? | Most: CA_3, 11,188,180 units.<br>Least: CA_4, 4,103,676 units. |
| DW-M5-006 | In the M5 sales data (29 January 2011 to 24 April 2016), which three stores sold the most units over the whole period, and how many did each sell? | CA_3: 11,188,180 units; CA_1: 7,698,216 units; TX_2: 7,214,384 units. |
| DW-M5-007 | In the M5 sales data (29 January 2011 to 24 April 2016), which state sold the most units overall? | CA, with 28,675,547, ahead of TX (18,899,006) and WI (18,120,856). |
| DW-M5-010 | In the M5 sales data (29 January 2011 to 24 April 2016), how many more units did the California stores sell than the Texas stores over the whole period? | 9,776,541 more units (California 28,675,547, Texas 18,899,006). |
| DW-M5-013 | In the M5 sales data (29 January 2011 to 24 April 2016), which product category sold the fewest units over the whole period, and how many? | HOBBIES, 6,124,800 units. |
| DW-M5-017 | In the M5 sales data (29 January 2011 to 24 April 2016), which department sold the most units over the whole period, and what share of all units was that? | FOODS_3, 32,372,076 units (49.3% of all units). |
| DW-DC-003 | In the DataCo orders data (1 January 2015 to 31 January 2018), which market had the most orders, and which the fewest? | Most: Europe, 18,561 orders.<br>Least: Africa, 3,854 orders. |
| DW-DC-006 | In the DataCo orders data (1 January 2015 to 31 January 2018), which region had the most orders, and how many? | Western Europe, 10,010 orders. |
| DW-DC-008 | In the DataCo orders data (1 January 2015 to 31 January 2018), which shipping mode was used for the most orders, and for what share of all orders? | Standard Class, 39,324 orders (59.8% of all orders). |
| DW-DC-012 | In the DataCo orders data (1 January 2015 to 31 January 2018), among delivered orders, which shipping mode had the highest mean delay (actual minus scheduled shipping days), and what was it? | Second Class, 2.0 days on average. |

## Dataset-wide aggregation

| ID | Question | Real answer |
|---|---|---|
| DW-M5-002 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store CA_2 sell over the whole period? | 5,685,475 units. |
| DW-M5-003 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store CA_1 sell over the whole period? | 7,698,216 units. |
| DW-M5-004 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store TX_1 sell over the whole period? | 5,595,292 units. |
| DW-M5-005 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store WI_3 sell over the whole period? | 6,427,782 units. |
| DW-M5-008 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units were sold by the Texas stores (TX_1, TX_2, TX_3) over the whole period? | 18,899,006 units. |
| DW-M5-009 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units were sold by the Wisconsin stores (WI_1, WI_2, WI_3) over the whole period? | 18,120,856 units. |
| DW-M5-011 | In the M5 sales data (29 January 2011 to 24 April 2016), what share of all units sold came from the California stores? | 43.6% (28,675,547 of 65,695,409 units). |
| DW-M5-012 | In the M5 sales data (29 January 2011 to 24 April 2016), how many total units did the FOODS category sell? | 45,089,939 units, against 14,480,670 for HOUSEHOLD and 6,124,800 for HOBBIES. |
| DW-M5-014 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did the FOODS_3 department sell over the whole period? | 32,372,076 units. |
| DW-M5-015 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did the HOUSEHOLD_1 department sell over the whole period? | 11,500,526 units. |
| DW-M5-016 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did the HOBBIES_1 department sell over the whole period? | 5,596,460 units. |
| DW-M5-018 | In the M5 sales data (29 January 2011 to 24 April 2016), what percentage of all units sold were in the FOODS category? | 68.6% (45,089,939 of 65,695,409 units). |
| DW-M5-020 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store CA_1 sell in July 2012? | 126,739 units. |
| DW-M5-021 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store CA_4 sell in September 2014? | 71,481 units. |
| DW-M5-022 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store CA_3 sell in September 2012? | 184,289 units. |
| DW-M5-023 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store CA_2 sell in September 2014? | 80,729 units. |
| DW-M5-024 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store WI_3 sell in March 2011? | 97,867 units. |
| DW-M5-025 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store CA_2 sell in June 2013? | 100,712 units. |
| DW-M5-026 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store WI_3 sell in January 2015? | 91,958 units. |
| DW-M5-027 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did store TX_3 sell in March 2016? | 117,252 units. |
| DW-M5-030 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did all stores together sell in July 2011? | 819,820 units. |
| DW-M5-031 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units did all stores together sell in March 2012? | 986,894 units. |
| DW-DC-004 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders were placed in the Europe market? | 18,561 orders. |
| DW-DC-005 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders were placed in the Pacific Asia market? | 17,577 orders. |
| DW-DC-009 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders used Same Day shipping? | 3,571 orders. |
| DW-DC-010 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders were cancelled (delivery status 'Shipping canceled'), and what share of all orders is that? | 2,855 orders (4.3% of all orders). |
| DW-DC-011 | In the DataCo orders data (1 January 2015 to 31 January 2018), among the delivered (not cancelled) orders, what share arrived later than scheduled? | 57.3% (36,048 of 62,897 delivered orders). |
| DW-DC-013 | In the DataCo orders data (1 January 2015 to 31 January 2018), among delivered First Class orders, what share arrived later than scheduled? | 100.0%. |

## Dataset facts

| ID | Question | Real answer |
|---|---|---|
| DW-M5-019 | In the M5 sales data, how many distinct items does each product category have? | FOODS: 1,437 items; HOUSEHOLD: 1,047 items; HOBBIES: 565 items. |
| DW-M5-052 | In the M5 sales data, how many stores, items and states does the data cover? | 10 stores, 3,049 items and 3 states. |
| DW-M5-053 | In the M5 sales data, which stores are in Wisconsin? | WI_1, WI_2, WI_3. |
| DW-M5-054 | In the M5 sales data, how many stores does each state have? | CA: 4; TX: 3; WI: 3. |
| DW-M5-055 | In the M5 sales data, how many item-store combinations (rows) does the sales table have? | 30,490. |
| DW-M5-056 | In the M5 competition's training data (the sales before the final 28-day evaluation period), how many days does it cover, and what are its first and last dates? | 1,913 days, from 2011-01-29 (a Saturday) to 2016-04-24 (a Sunday). |
| DW-DC-001 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders are there, and how many order lines? | 65,752 orders and 180,519 order lines. |
| DW-DC-002 | In the DataCo orders data, what period do the order dates cover? | From 2015-01-01 to 2018-01-31. |
| DW-DC-007 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many regions and how many markets are there? | 23 regions and 5 markets. |

## Dataset-wide temporal

| ID | Question | Real answer |
|---|---|---|
| DW-M5-028 | In the M5 sales data (29 January 2011 to 24 April 2016), in which month (counting complete calendar months only) did store CA_1 sell the most units, and how many? | August 2013, 147,275 units. |
| DW-M5-029 | In the M5 sales data (29 January 2011 to 24 April 2016), in which month (counting complete calendar months only) did store WI_3 sell the most units, and how many? | June 2012, 135,098 units. |
| DW-M5-032 | In the M5 sales data (29 January 2011 to 24 April 2016), on which date were the most units sold across all stores, and how many? | 2016-03-06, 57,218 units. |
| DW-M5-033 | In the M5 sales data (29 January 2011 to 24 April 2016), which calendar year had the most units sold among 2012, 2013, 2014 and 2015? | 2015, 13,800,811 units (2012: 12,061,837, 2013: 13,135,753, 2014: 13,089,776). |
| DW-M5-034 | In the M5 sales data (29 January 2011 to 24 April 2016), which day of the week had the highest average daily sales across all stores, and which the lowest? | Highest: Saturday, about 41,547 units a day.<br>Lowest: Wednesday, about 30,010 units a day. |
| DW-M5-035 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units were sold across all stores on 2012-12-25? | 11 units. |
| DW-M5-036 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units were sold across all stores on 2013-12-25? | 20 units. |
| DW-M5-037 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units were sold across all stores on 2014-11-27? | 21,844 units. |
| DW-M5-038 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units were sold across all stores on 2015-07-04? | 37,489 units. |
| DW-M5-039 | In the M5 sales data (29 January 2011 to 24 April 2016), on what date was the Super Bowl in 2016 according to the M5 calendar? | 2016-02-07. |
| DW-M5-040 | In the M5 sales data (29 January 2011 to 24 April 2016), on what date was Easter in 2014 according to the M5 calendar? | 2014-04-20. |
| DW-M5-041 | In the M5 sales data (29 January 2011 to 24 April 2016), on what date was Easter in 2015 according to the M5 calendar? | 2015-04-05. |
| DW-M5-042 | In the M5 sales data (29 January 2011 to 24 April 2016), on what date was Thanksgiving in 2013 according to the M5 calendar? | 2013-11-28. |
| DW-M5-043 | In the M5 sales data (29 January 2011 to 24 April 2016), on how many days in 2015 did SNAP benefits apply in California? | 120 days. |
| DW-DC-014 | In the DataCo orders data (1 January 2015 to 31 January 2018), in which month were the most orders placed, and how many? | December 2017, 2,124 orders. |
| DW-DC-015 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders were placed in June 2015? | 1,725 orders. |
| DW-DC-016 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders were placed in March 2016? | 1,764 orders. |
| DW-DC-017 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders were placed in September 2017? | 1,723 orders. |
| DW-DC-018 | In the DataCo orders data (1 January 2015 to 31 January 2018), how many orders were placed in each of 2015, 2016 and 2017? | 2015: 20,904; 2016: 20,859; 2017: 21,866. |

## Dataset-wide item-level

| ID | Question | Real answer |
|---|---|---|
| DW-M5-044 | In the M5 sales data (29 January 2011 to 24 April 2016), which item sold the most units across all stores over the whole period, and how many? | FOODS_3_090, 1,002,529 units. |
| DW-M5-045 | In the M5 sales data (29 January 2011 to 24 April 2016), which item sold the most units at store CA_4 over the whole period, and how many? | FOODS_3_090, 52,264 units. |
| DW-M5-046 | In the M5 sales data (29 January 2011 to 24 April 2016), which item sold the most units at store WI_2 over the whole period, and how many? | FOODS_3_226, 69,966 units. |
| DW-M5-047 | In the M5 sales data (29 January 2011 to 24 April 2016), which three items in the HOBBIES category sold the most units across all stores over the whole period, and how many each? | HOBBIES_1_371: 122,565 units; HOBBIES_1_348: 105,876 units; HOBBIES_1_268: 95,171 units. |
| DW-M5-048 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units of item HOUSEHOLD_1_473 were sold across all stores over the whole period? | 57,993 units. |
| DW-M5-049 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units of item FOODS_1_111 were sold across all stores over the whole period? | 2,198 units. |
| DW-M5-050 | In the M5 sales data (29 January 2011 to 24 April 2016), how many units of item HOUSEHOLD_1_303 were sold across all stores over the whole period? | 148,818 units. |
| DW-M5-051 | In the M5 sales data (29 January 2011 to 24 April 2016), how many of the 30,490 item-store combinations recorded no sales at all over the whole period? | 0 combinations. |
