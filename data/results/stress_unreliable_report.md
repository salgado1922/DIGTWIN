## Experiment: stress_unreliable

| Policy | cost per hour | mean tardiness | pct tardy | mean flow time | avg wip | n failures | n pms |
|---|---|---|---|---|---|---|---|
| DQN | 2687.5 ± 353.8 | 969.2 ± 185.6 | 94.4 ± 1.7 | 1172.3 ± 186.0 | 117.4 ± 18.5 | 93.0 ± 1.6 | 2.7 ± 3.2 |
| SETUP+CBM60 | 3428.5 ± 602.3 | 1243.0 ± 219.1 | 95.4 ± 2.2 | 1448.3 ± 218.0 | 120.4 ± 17.6 | 93.2 ± 2.3 | 3.9 ± 1.7 |
| GA-BEST | 3453.4 ± 498.0 | 1076.1 ± 182.1 | 96.5 ± 3.1 | 1283.0 ± 181.8 | 102.8 ± 15.5 | 90.6 ± 3.3 | 7.6 ± 4.6 |


Paired comparison vs **SETUP+CBM60** (cost/hour, CRN, negative = better):

- DQN: -21.6% (Δ=-741.0 ± 548.6, p=0.0137, significant (p<0.05))
- GA-BEST: +0.7% (Δ=+24.8 ± 510.6, p=0.9148, not significant)
