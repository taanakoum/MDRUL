| Arm | MAE s | Filtered s | Worst tool | Bias slope | Coverage 90% (width s) | NLL | Outage rise s | vs parent | vs elapsed |
|---|---|---|---|---|---|---|---|---|---|
| constant | 991 | 1067 | T10 1445 | -0.56 | | | | | |
| elapsed_life | 748 | 748 | T5 1545 | -1.06 | | | | | |
| age_only | 725 | 743 | T5 1555 | -0.96 | | | | | |
| ridge_usage_context | 731 | 794 | T10 1488 | -0.96 | | | | | |
| ridge_usage_abs | 551 | 462 | T10 1271 | -0.53 | | | | | |
| ridge_usage_rel | 624 | 488 | T10 1392 | -0.68 | | | | | |
| wp09_A0 | 683 | 627 | T10 1097 | -0.65 | 0.88 (3836) | 8.42 | 112 |  | -65 [-265, 130], 5/10 |
| wp09_A1 | 708 | 587 | T10 1147 | -0.65 | 0.85 (3705) | 8.42 | 119 | +25 [-16, 69], 4/10 | -39 [-255, 172], 5/10 |
| t_none | 758 | 562 | T5 1286 | -0.54 | 0.87 (4265) | 8.46 | 67 | +49 [-52, 168], 5/10 | +10 [-198, 235], 6/10 |
| m1_zero | 695 | 574 | T10 1112 | -0.63 | 0.86 (3816) | 8.39 | 103 | -13 [-55, 27], 6/10 | -53 [-306, 183], 5/10 |
| m1_physical | 723 | 584 | T10 1197 | -0.68 | 0.83 (3693) | 8.43 | 101 | +15 [-11, 37], 4/10 | -25 [-237, 187], 5/10 |

Seed noise: wp09_A1 alone moves by up to 6.7% between seeds (168 s on one tool). Smaller gains are not distinguishable from a random start.
