## Experiment: stress_tight_dd

| Policy | cost per hour | mean tardiness | pct tardy | mean flow time | avg wip | n failures | n pms |
|---|---|---|---|---|---|---|---|
| GA-BEST | 587.3 ± 146.0 | 122.3 ± 37.1 | 78.3 ± 3.5 | 266.7 ± 37.7 | 17.6 ± 2.9 | 53.2 ± 5.6 | 108.0 ± 8.0 |
| SETUP+CBM60 | 761.7 ± 169.2 | 138.7 ± 42.5 | 78.0 ± 4.0 | 283.0 ± 44.0 | 19.0 ± 3.4 | 65.2 ± 4.8 | 54.0 ± 5.1 |
| DQN | 907.4 ± 258.9 | 169.0 ± 61.6 | 89.6 ± 3.8 | 316.6 ± 61.8 | 21.7 ± 5.4 | 67.0 ± 6.0 | 63.0 ± 12.2 |


Paired comparison vs **SETUP+CBM60** (cost/hour, CRN, negative = better):

- GA-BEST: -22.9% (Δ=-174.4 ± 122.6, p=0.0105, significant (p<0.05))
- DQN: +19.1% (Δ=+145.6 ± 146.2, p=0.0507, not significant)
