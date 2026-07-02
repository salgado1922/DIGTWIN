## Experiment: stress_low_load

| Policy | cost per hour | mean tardiness | pct tardy | mean flow time | avg wip | n failures | n pms |
|---|---|---|---|---|---|---|---|
| GA-BEST | 253.9 ± 34.8 | 27.5 ± 12.4 | 27.9 ± 5.4 | 189.4 ± 16.0 | 10.7 ± 1.1 | 46.1 ± 4.4 | 100.7 ± 5.4 |
| SETUP+CBM60 | 289.8 ± 52.3 | 27.7 ± 11.8 | 27.6 ± 4.4 | 189.8 ± 14.0 | 10.7 ± 1.0 | 55.2 ± 3.3 | 49.2 ± 4.4 |
| DQN | 356.6 ± 104.9 | 45.6 ± 27.6 | 43.7 ± 9.2 | 227.5 ± 33.2 | 12.9 ± 2.2 | 47.4 ± 4.8 | 102.0 ± 11.5 |


Paired comparison vs **SETUP+CBM60** (cost/hour, CRN, negative = better):

- GA-BEST: -12.4% (Δ=-35.9 ± 29.4, p=0.0220, significant (p<0.05))
- DQN: +23.1% (Δ=+66.8 ± 77.8, p=0.0840, not significant)
