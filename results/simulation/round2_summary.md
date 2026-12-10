# Round 2 results

## (1) 3R gain bias vs signal processing (seeds 1-10)

| variant | config | n | scale error % | pitch-pair error % | inertia error % | velocity nRMSE % |
|---|---|---|---|---|---|---|
| base | I | 10 | -10.7$\pm$6.3 | -0.0$\pm$1.6 | 5.3 | 1.82 |
| base | V | 10 | 12.7$\pm$12.1 | 4.1$\pm$12.9 | 9.7 | 2.23 |
| noisefree | I | 10 | -10.1$\pm$6.2 | 0.0$\pm$1.6 | 5.1 | 1.82 |
| noisefree | V | 10 | 12.6$\pm$12.1 | 4.2$\pm$13.0 | 9.7 | 2.24 |
| sg3 | I | 10 | -11.3$\pm$6.4 | 0.1$\pm$1.0 | 5.8 | 1.53 |
| sg3 | V | 10 | 13.1$\pm$12.1 | 3.2$\pm$12.9 | 8.7 | 2.08 |
| sg10 | I | 10 | -19.8$\pm$7.2 | -3.4$\pm$1.5 | 10.5 | 3.59 |
| sg10 | V | 10 | 13.8$\pm$12.3 | 3.7$\pm$12.9 | 14.7 | 3.96 |
| h5 | I | 10 | -13.9$\pm$6.6 | -0.9$\pm$0.7 | 6.9 | 1.82 |
| h5 | V | 10 | 13.2$\pm$12.8 | 3.6$\pm$13.4 | 9.8 | 2.23 |
| h20 | I | 10 | -8.8$\pm$6.3 | 0.6$\pm$1.8 | 4.5 | 1.73 |
| h20 | V | 10 | 12.3$\pm$10.8 | 4.3$\pm$11.5 | 9.1 | 2.20 |
| exact | I | 10 | -9.0$\pm$6.1 | 0.8$\pm$1.8 | 4.8 | 1.48 |
| exact | V | 10 | 12.1$\pm$12.1 | 4.6$\pm$13.0 | 8.3 | 1.90 |
| oraclegain | I | 10 | 0.0$\pm$0.0 | 0.0$\pm$0.0 | 2.8 | 1.70 |
| oraclegain | V | 10 | 0.0$\pm$0.0 | 0.0$\pm$0.0 | 3.7 | 2.38 |
| exact_oracle | I | 10 | 0.0$\pm$0.0 | 0.0$\pm$0.0 | 1.6 | 1.33 |
| exact_oracle | V | 10 | 0.0$\pm$0.0 | 0.0$\pm$0.0 | 3.1 | 2.09 |

Training loss with learned gains minus loss with true gains (relative to the latter; negative = learned gains fit better):

* base vs oraclegain, I: mean -12.07 %, range -25.80 to -3.53 %, negative in 10/10 seeds
* base vs oraclegain, V: mean -6.04 %, range -13.04 to -0.66 %, negative in 10/10 seeds
* exact vs exact_oracle, I: mean +0.04 %, range -6.11 to +5.15 %, negative in 4/10 seeds
* exact vs exact_oracle, V: mean -16.10 %, range -29.83 to -5.28 %, negative in 10/10 seeds

## (2) Training length: 3000 vs 10,000 iterations (seeds 1-20)

| case | method | config | n | velocity 3k | velocity 10k | current 3k | current 10k | gamma err 3k | gamma err 10k | inertia 3k | inertia 10k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2R gear | EM-DeLaN | I | 20 | 1.85 | 1.47 | 1.80 | 1.49 | 1.9 | 1.2 | 1.3 | 1.2 |
| 2R coupled | EM-DeLaN | I | 20 | 1.81 | 1.40 | 1.56 | 1.26 | 1.6 | 1.1 | 1.0 | 0.9 |
| 3R gear | EM-DeLaN | I | 20 | 1.39 | 1.00 | 2.38 | 1.81 | 11.3 | 30.7 | 4.8 | 12.0 |
| 3R coupled | EM-DeLaN | I | 20 | 1.76 | 1.20 | 2.30 | 1.67 | 11.3 | 31.0 | 5.5 | 14.5 |
| 2R gear | QS-DeLaN | I | 20 | 5.31 | 5.20 | 12.41 | 12.35 | 1.1 | 1.0 | 1.0 | 0.6 |
| 2R coupled | QS-DeLaN | I | 20 | 5.15 | 5.09 | 11.64 | 11.59 | 1.1 | 1.3 | 1.0 | 0.7 |
| 3R gear | QS-DeLaN | I | 20 | 4.16 | 4.12 | 17.39 | 17.30 | 10.8 | 30.0 | 4.9 | 12.3 |
| 3R coupled | QS-DeLaN | I | 20 | 4.75 | 4.61 | 16.87 | 16.78 | 10.6 | 30.2 | 5.9 | 14.9 |
| 2R gear | EM-DeLaN | V | 20 | 1.87 | 1.41 | 2.96 | 2.70 | 3.3 | 3.1 | 1.6 | 1.6 |
| 2R coupled | EM-DeLaN | V | 20 | 1.74 | 1.30 | 3.03 | 2.79 | 3.2 | 3.0 | 2.1 | 2.1 |
| 3R gear | EM-DeLaN | V | 20 | 1.65 | 1.06 | 6.76 | 5.87 | 11.1 | 16.3 | 6.2 | 7.7 |
| 3R coupled | EM-DeLaN | V | 20 | 2.05 | 1.24 | 6.89 | 5.69 | 13.1 | 18.5 | 8.0 | 9.4 |
| 2R gear | QS-DeLaN | V | 20 | 5.38 | 5.27 | 12.54 | 12.43 | 4.4 | 3.9 | 2.2 | 2.5 |
| 2R coupled | QS-DeLaN | V | 20 | 5.23 | 5.13 | 11.84 | 11.75 | 3.4 | 2.9 | 2.9 | 2.8 |
| 3R gear | QS-DeLaN | V | 20 | 4.38 | 4.25 | 18.54 | 18.02 | 13.2 | 22.0 | 8.0 | 11.2 |
| 3R coupled | QS-DeLaN | V | 20 | 4.97 | 4.73 | 18.06 | 17.45 | 15.2 | 24.8 | 9.7 | 13.1 |
