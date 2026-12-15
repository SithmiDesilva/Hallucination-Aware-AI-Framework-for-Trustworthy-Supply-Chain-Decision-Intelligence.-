| check | claim | n | of | share | note |
|---|---|---|---|---|---|
| 1a | zero-sales days (no demand, or out of stock in reality?) | 2981234 | 4775534 | 62.43% | observed data cannot distinguish the two readings |
| 1b | zero-sales days inside a run of >= 28 zero days | 835118 | 2981234 | 28.01% | likely real stockout or delisting rather than lack of demand |
| 1c | days with zero demand while simulated stock was 0 (stock 0, shortfall 0) | 61563 | 4691534 | 1.31% | simulated 'out of stock' that no customer noticed |
| 2a | days where simulated sales < observed sales (simulated shortfall) | 58169 | 4691534 | 1.24% | observed units_sold vs simulated sim_units_sold disagree |
| 2b | item-weeks containing at least one such day | 37886 | 672362 | 5.63% | weekly cards: observed units_sold and shortfall appear side by side |
| 3a | simulated shortfall days with trailing-28-day mean demand = 0 (ROP = 0) | 68 | 58169 | 0.12% | shortfall caused by the policy collapsing after a zero stretch |
| 3b | simulated shortfall units on those days | 156 | 198940 | 0.08% | share of all simulated shortfall units |
| 4a | series whose first priced day is after the first calendar day (launched late) | 1845 | 3000 | 61.50% | questions before launch are unanswerable (not on sale), not 0 units |
| 4b | series-days dropped because the item had no price | 1047466 | 5823000 | 17.99% | no gaps inside a series (checked): all dropped days are before launch |
| 5a | Walmart weeks that straddle two calendar months | 56 | 278 | 20.14% | monthly total != sum of weekly cards; week and month questions need explicit dates |
