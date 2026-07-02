## Experiment: stress_high_load

| Policy | cost per hour | mean tardiness | pct tardy | mean flow time | avg wip | n failures | n pms |
|---|---|---|---|---|---|---|---|
| GA-BEST | 1046.3 ± 344.9 | 229.1 ± 83.6 | 79.8 ± 6.5 | 432.6 ± 87.0 | 33.8 ± 7.9 | 63.9 ± 5.7 | 103.6 ± 11.3 |
| SETUP+CBM60 | 1342.7 ± 280.0 | 244.4 ± 66.0 | 74.9 ± 4.0 | 446.0 ± 68.2 | 35.3 ± 6.6 | 74.3 ± 3.7 | 58.2 ± 6.5 |
| DQN | 1692.4 ± 244.4 | 340.8 ± 68.8 | 85.2 ± 1.9 | 546.3 ± 68.4 | 53.5 ± 12.1 | 84.9 ± 6.3 | 22.2 ± 10.8 |


Paired comparison vs **SETUP+CBM60** (cost/hour, CRN, negative = better):

- GA-BEST: -22.1% (Δ=-296.4 ± 181.2, p=0.0049, significant (p<0.05))
- DQN: +26.0% (Δ=+349.7 ± 176.3, p=0.0015, significant (p<0.05))
