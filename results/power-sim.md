# H1 power simulation

`scripts/power_sim.py --runs 300 --boot 1000`, numpy seed 1, items `armA-pilot.jsonl` (patterns p4). Errors independent of the partners' and between the two models; 5% both/neither.

## True gap +0 points in every language and direction

| Rule | id | vi | mr | ta | te | ml | >=3 of 6 | >=4 of 6 | >=5 of 6 |
|---|---|---|---|---|---|---|---|---|---|
| single system | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| better of two (frozen selection) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Share of runs in which one direction passes with no true gap (per direction, 300 runs):

- single system: 0.0% to 0.0%
- better of two: 0.0% to 0.0%

## True gap +10 points in every language and direction

| Rule | id | vi | mr | ta | te | ml | >=3 of 6 | >=4 of 6 | >=5 of 6 |
|---|---|---|---|---|---|---|---|---|---|
| single system | 0.72 | 0.75 | 0.74 | 0.73 | 0.59 | 0.64 | 0.90 | 0.72 | 0.43 |
| better of two (frozen selection) | 0.57 | 0.58 | 0.56 | 0.53 | 0.35 | 0.42 | 0.68 | 0.33 | 0.09 |

## True gap +15 points in every language and direction

| Rule | id | vi | mr | ta | te | ml | >=3 of 6 | >=4 of 6 | >=5 of 6 |
|---|---|---|---|---|---|---|---|---|---|
| single system | 0.99 | 0.99 | 1.00 | 0.99 | 0.92 | 0.93 | 1.00 | 1.00 | 1.00 |
| better of two (frozen selection) | 0.98 | 0.99 | 0.99 | 0.98 | 0.85 | 0.83 | 1.00 | 1.00 | 0.96 |

