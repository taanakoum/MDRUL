| Arm | MAE s | Filtered s | Worst tool | Bias slope | Coverage 90% (width s) | NLL | Outage rise s | vs parent | vs elapsed |
|---|---|---|---|---|---|---|---|---|---|
| constant | 991 | 1067 | T10 1445 | -0.56 | | | | | |
| elapsed_life | 748 | 748 | T5 1545 | -1.06 | | | | | |
| age_only | 725 | 743 | T5 1555 | -0.96 | | | | | |
| ridge_usage_context | 731 | 794 | T10 1488 | -0.96 | | | | | |
| ridge_usage_abs | 551 | 462 | T10 1271 | -0.53 | | | | | |
| ridge_usage_rel | 624 | 488 | T10 1392 | -0.68 | | | | | |
| wp09_A1 | 708 | 587 | T10 1147 | -0.65 | 0.85 (3705) | 8.42 | 119 |  | -39 [-255, 172], 5/10 |
| m1_physical | 723 | 584 | T10 1197 | -0.68 | 0.83 (3693) | 8.43 | 101 | +15 [-11, 37], 4/10 | -25 [-237, 187], 5/10 |
| m3_location | 792 | 836 | T5 1495 | -0.91 | 0.93 (5772) | 8.45 | 93 | +70 [-100, 272], 6/10 | +45 [-144, 234], 5/10 |
| m11_compact | 708 | 617 | T10 1119 | -0.65 | 0.93 (5462) | 8.46 | 102 | -15 [-41, 12], 7/10 | -40 [-269, 183], 5/10 |

Seed noise: wp09_A1 alone moves by up to 6.7% between seeds (168 s on one tool). Smaller gains are not distinguishable from a random start.
