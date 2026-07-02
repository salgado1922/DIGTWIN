## Experiment: three_tier

| Policy | cost per hour | mean tardiness | pct tardy | mean flow time | avg wip | n failures | n pms |
|---|---|---|---|---|---|---|---|
| GA-BEST | 453.6 ± 107.9 | 82.3 ± 31.1 | 52.3 ± 7.5 | 267.5 ± 35.9 | 17.8 ± 2.8 | 53.7 ± 3.1 | 107.3 ± 5.8 |
| SETUP+CBM60 | 609.9 ± 158.7 | 98.8 ± 39.0 | 51.7 ± 6.6 | 283.0 ± 44.0 | 19.0 ± 3.4 | 65.2 ± 4.8 | 54.0 ± 5.1 |
| DQN | 762.3 ± 197.9 | 132.5 ± 52.0 | 74.2 ± 6.3 | 334.6 ± 53.4 | 22.9 ± 4.9 | 64.0 ± 6.2 | 77.3 ± 13.9 |
| FIFO | 1163.1 ± 246.5 | 239.6 ± 65.1 | 82.1 ± 6.3 | 444.5 ± 66.5 | 29.5 ± 5.1 | 82.1 ± 4.2 | 0.0 ± 0.0 |


Paired comparison vs **FIFO** (cost/hour, CRN, negative = better):

- GA-BEST: -61.0% (Δ=-709.5 ± 179.5, p=0.0000, significant (p<0.05))
- SETUP+CBM60: -47.6% (Δ=-553.2 ± 174.3, p=0.0001, significant (p<0.05))
- DQN: -34.5% (Δ=-400.8 ± 159.4, p=0.0003, significant (p<0.05))
