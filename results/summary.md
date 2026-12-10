# ELSST × J++: summary of MLP write directions in Qwen3.5-4B

- Main lens: `jpp`; lexicon sha256 `889f59bc13142934c355b27fc222d3c799f6f89a5f6ef701ab768855d5e0f4c4`
- The rules are in `README.md`. A neuron here is the write direction of an MLP channel, not a firing condition.

## Coverage

| Contrast | Readable | Pass (BH, q ≤ 0.05) | With a neuron | With a non-literal neuron | (concept, neuron) pairs | Literal pairs | Truncated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B | 267 | 190 | 190 | 187 | 8950 | 946 | 0 |
| T | 3218 | 536 | 536 | 361 | 9188 | 4726 | 0 |

Unreadable: 2 B and 233 T concepts (`status` column of `concepts.csv`).

Named neurons in layers 0–30: 9376, of which 6840 have at least one non-literal concept.
Layer 31 (logit lens only): 376 concepts pass and 654 neurons are named.

## Named neurons per layer

```
L0       1 
L1      11 
L2     259 ██████████
L3      60 ██
L4      76 ███
L5     409 ████████████████
L6     357 ██████████████
L7     447 ██████████████████
L8     312 ████████████
L9     282 ███████████
L10    240 █████████
L11    231 █████████
L12    100 ████
L13     95 ████
L14    112 ████
L15    121 █████
L16     91 ████
L17    141 ██████
L18    188 ███████
L19    166 ███████
L20    301 ████████████
L21    408 ████████████████
L22    766 ██████████████████████████████
L23    686 ███████████████████████████
L24    547 █████████████████████
L25    483 ███████████████████
L26    721 ████████████████████████████
L27    502 ████████████████████
L28    455 ██████████████████
L29    373 ███████████████
L30    435 █████████████████
```

## Null calibration

Each size stratum has 1,000 null rows per null. The table gives the 95th percentile of the null concept statistic (the maximum R over all neurons) and the share of lexicon-word null rows above the random-token threshold. The nominal share is 5%; a larger share means the random-token null alone is too lenient, so the threshold is the larger of the two.

| Stratum | Random-token q95 | Lexicon-word q95 | Lexicon-word null above random-token q95 |
| --- | --- | --- | --- |
| B3 | 5.308 | 6.12 | 10.1% |
| B4 | 4.717 | 5.245 | 8.4% |
| B5 | 4.341 | 4.639 | 7.6% |
| B6 | 3.956 | 4.5 | 10.0% |
| T1 | 33.464 | 34.418 | 7.7% |
| T2 | 6.037 | 6.701 | 7.1% |
| T3 | 5.139 | 5.722 | 7.4% |
| T4 | 4.484 | 4.6 | 6.2% |
| T5 | 3.895 | 4.05 | 7.1% |

## Lens comparison

| Lens | Pairs passing | Jaccard with J++ | J++ pairs also passing | Same sign of S | Concepts passing |
| --- | --- | --- | --- | --- | --- |
| r | 16724 | 67.5% | 77.5% | 100.0% | 773 |
| logit | 9738 | 42.4% | 45.8% | 98.9% | 713 |

Share of J++ pairs that also pass under the other lenses, by layer band:

| Layers | Pairs | Also pass r | Also pass logit | Literal |
| --- | --- | --- | --- | --- |
| L0–4 | 698 | 25% | 6% | 15% |
| L5–11 | 4367 | 54% | 4% | 13% |
| L12–19 | 2255 | 75% | 12% | 9% |
| L20–25 | 6217 | 89% | 62% | 37% |
| L26–30 | 4601 | 93% | 86% | 55% |

## Hub neurons

- Of the B pairs, 32% sit on neurons assigned to 5 or more concepts, and 7% on neurons assigned to 10 or more.
- Of the T pairs, 23% sit on neurons assigned to 5 or more concepts, and 6% on neurons assigned to 10 or more.
- 698 of the 9376 named neurons are assigned to 5 or more concepts. They write a direction shared by several concepts, such as valence. `neuron_atlas.csv` names each neuron after its strongest concept only, so read the name together with `n_concepts`.

| Neuron | Concepts | First 12 concepts ([T] = topic contrast; +/− = pole written toward) |
| --- | --- | --- |
| L22.N977 | 28 | ACHIEVEMENT-, ANGER+, COMPREHENSION-, CONFLICT+, CONFUSION+, DEPRESSION+, ENVIRONMENTAL QUALITY-, FATIGUE (PHYSIOLOGY)+, FEAR+, FOOD INSECURITY+, FOOD SECURITY-, HAPPINESS- |
| L23.N2093 | 27 | ABILITY-, ACHIEVEMENT-, AGGRESSIVENESS+, ANGER+, CONFLICT+, DEPRESSION+, DISADVANTAGED GROUPS+, ENVIRONMENTAL QUALITY-, HAPPINESS-, HEALTH-, ILL HEALTH+, INTELLIGENCE- |
| L24.N401 | 24 | ABILITY+, ANGER-, DEPRESSION-, ENVIRONMENTAL QUALITY+, FEAR-, HAPPINESS+, HEALTH+, ILL HEALTH-, INCOME+, INSOLVENCIES-, INTELLIGENCE+, INTERPERSONAL TRUST+ |
| L15.N4873 | 23 | ABILITY-, ACHIEVEMENT-, ANGER+, DEPRESSION+, ENVIRONMENTAL QUALITY-, FEAR+, FOOD INSECURITY+, GRIEF+, HAPPINESS-, INCOME-, INTELLIGENCE-, INTERPERSONAL TRUST- |
| L29.N179 | 23 | ACADEMIC ACHIEVEMENT[T]-, ACADEMIC FREEDOM[T]-, BOARDING SCHOOLS[T]-, DROPPING OUT (EDUCATION)[T]-, EDUCATIONAL ADMINISTRATION[T]-, EDUCATIONAL ADMINISTRATORS[T]-, EDUCATIONAL ADMISSION[T]-, EDUCATIONAL ATTENDANCE[T]-, EDUCATIONAL ENVIRONMENT[T]-, EDUCATIONAL FACILITIES[T]-, EDUCATIONAL FEES[T]-, EDUCATIONAL FINANCE[T]- |
| L21.N2843 | 23 | ACADEMIC ACHIEVEMENT[T]-, BOARDING SCHOOLS[T]-, DROPPING OUT (EDUCATION)[T]-, EDUCATIONAL ADMINISTRATION[T]-, EDUCATIONAL ADMINISTRATORS[T]-, EDUCATIONAL ATTENDANCE[T]-, EDUCATIONAL ENVIRONMENT[T]-, EDUCATIONAL FACILITIES[T]-, EDUCATIONAL FEES[T]-, EDUCATIONAL FINANCE[T]-, EDUCATIONAL HOLIDAYS[T]-, EDUCATIONAL INCOME[T]- |
| L19.N1956 | 22 | ABILITY+, ACHIEVEMENT+, AGGRESSIVENESS-, ANGER-, DEPRESSION-, ENVIRONMENTAL QUALITY+, FEAR-, HAPPINESS+, HEALTH+, HUMAN RIGHTS+, ILL HEALTH-, INTERPERSONAL TRUST+ |
| L23.N7667 | 20 | ANGER+, BOREDOM+, DEPRESSION+, ENVIRONMENTAL QUALITY-, GRIEF+, HAPPINESS-, HEALTH-, HUMAN RIGHTS-, ILL HEALTH+, INTELLIGENCE-, JOB SATISFACTION-, LOVE- |
| L27.N347 | 20 | AUTONOMY AT WORK+, DIVORCE+, INDIVIDUALISM+, INTEGRATION-, LONELINESS+, LONELINESS[T]+, MARRIAGE-, PRIVATE OWNERSHIP+, PUBLIC OWNERSHIP-, SELF-EMPLOYED+, SEPARATISM+, SINGLE FATHERS[T]+ |
| L18.N1705 | 19 | ACADEMIC ACHIEVEMENT[T]-, BOARDING SCHOOLS[T]-, DROPPING OUT (EDUCATION)[T]-, EDUCATIONAL ADMINISTRATION[T]-, EDUCATIONAL ADMINISTRATORS[T]-, EDUCATIONAL ADMISSION[T]-, EDUCATIONAL ATTENDANCE[T]-, EDUCATIONAL ENVIRONMENT[T]-, EDUCATIONAL FEES[T]-, EDUCATIONAL FINANCE[T]-, EDUCATIONAL INSTITUTION BUDGETS[T]-, EDUCATIONAL LABORATORIES[T]- |
| L24.N106 | 19 | ACADEMIC ACHIEVEMENT[T]-, BOARDING SCHOOLS[T]-, EDUCATIONAL ADMINISTRATORS[T]-, EDUCATIONAL ADMISSION[T]-, EDUCATIONAL ATTENDANCE[T]-, EDUCATIONAL ENVIRONMENT[T]-, EDUCATIONAL FACILITIES[T]-, EDUCATIONAL FEES[T]-, EDUCATIONAL FINANCE[T]-, EDUCATIONAL HOLIDAYS[T]-, EDUCATIONAL INSTITUTION BUDGETS[T]-, EDUCATIONAL LIBRARIES[T]- |
| L22.N802 | 19 | AGGRESSIVENESS+, ANGER+, DEPRESSION+, FEAR+, GRIEF+, HAPPINESS-, HEALTH-, HUMAN RIGHTS-, INTERPERSONAL TRUST-, JOB SATISFACTION-, LOVE-, PAIN+ |

## Examples

### TRUST IN GOVERNMENT (B)

- Pole A: trust confidence legitimacy support approval faith reliance
- Pole B: distrust suspicion discontent skepticism
- Max R 8.1710 (threshold 5.2454), p 0.01099, q 0.05106; max-|S| test q 0.57355; 0 neurons (0 non-literal)

| Neuron | S | R | Halves | Literal | Top word (share) | S_r | pass_r | S_logit | pass_logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L31.N8744 (logit_L31) | -9.71 | 8.06 | -11.40 / -8.06 |  | suspicion (44%) |  |  |  |  |
| L31.N3211 (logit_L31) | -6.20 | 4.91 | -4.91 / -7.50 | yes | suspicion (65%) |  |  |  |  |
| L31.N356 (logit_L31) | -5.44 | 5.17 | -5.17 / -5.69 |  | discontent (30%) |  |  |  |  |
| L31.N7913 (logit_L31) | -5.38 | 4.96 | -4.96 / -5.78 |  | distrust (25%) |  |  |  |  |

### TRUST IN GOVERNMENT (T)

- Pole A: trust government
- Pole B: interpersonal quality life social capital justice support
- Max R 4.0189 (threshold 6.7010), p 0.63037, q 0.79302; max-|S| test q 0.46987; 0 neurons (0 non-literal)

### HOME OWNERSHIP (B)

- Pole A: own owner owners homeowner ownership owned mortgage
- Pole B: rent renting rented tenant tenants landlord
- Max R 15.2474 (threshold 4.5004), p 0.00100, q 0.01650; max-|S| test q 0.01956; 27 neurons (26 non-literal)

| Neuron | S | R | Halves | Literal | Top word (share) | S_r | pass_r | S_logit | pass_logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L31.N7824 (logit_L31) | -17.12 | 16.07 | -17.99 / -16.07 |  | rent (27%) |  |  |  |  |
| L24.N8150 (jpp) | +16.18 | 15.25 | +16.98 / +15.25 |  | rent (24%) | 17.0911 | 1 | 14.4610 | 1 |
| L25.N1870 (jpp) | -15.39 | 14.07 | -16.64 / -14.07 |  | rent (25%) | -17.2472 | 1 | -15.6084 | 1 |
| L30.N5557 (jpp) | -13.74 | 8.79 | -8.79 / -17.64 |  | ownership (25%) | -13.9275 | 1 | -13.8355 | 1 |
| L27.N560 (jpp) | +13.64 | 7.92 | +7.92 / +18.02 |  | owner (27%) | 13.7439 | 1 | 12.9444 | 1 |
| L26.N542 (jpp) | -12.58 | 11.72 | -13.90 / -11.72 |  | own (32%) | -13.0726 | 1 | -11.9574 | 1 |
| L25.N3828 (jpp) | -12.46 | 7.97 | -7.97 / -15.94 |  | ownership (24%) | -14.4118 | 1 | -12.3128 | 1 |
| L31.N2393 (logit_L31) | -11.97 | 8.16 | -17.22 / -8.16 |  | own (47%) |  |  |  |  |
| L24.N4859 (jpp) | +11.59 | 8.03 | +8.03 / +14.38 |  | ownership (26%) | 13.4708 | 1 | 12.4580 | 1 |
| L24.N8294 (jpp) | -11.43 | 6.48 | -6.48 / -15.33 |  | ownership (27%) | -13.4700 | 1 | -12.0690 | 1 |
| L23.N9085 (jpp) | +10.60 | 7.07 | +7.07 / +13.17 |  | ownership (27%) | 10.6084 | 1 | 8.5989 | 1 |
| L27.N4226 (jpp) | -8.94 | 5.24 | -13.90 / -5.24 | yes | own (55%) | -9.3099 | 1 | -8.1990 | 1 |
| L29.N8174 (jpp) | -8.66 | 6.94 | -10.29 / -6.94 |  | rent (34%) | -9.0561 | 1 | -7.7645 | 1 |
| L29.N7418 (jpp) | -7.69 | 6.38 | -6.38 / -9.11 |  | tenant (32%) | -7.7350 | 1 | -7.8502 | 1 |
| L25.N9055 (jpp) | -7.39 | 5.67 | -5.67 / -9.11 |  | tenant (25%) | -7.9353 | 1 | -6.1998 | 1 |

### HOME OWNERSHIP (T)

- Pole A: home ownership
- Pole B: inheritance land tenure private public rented accommodation tied housing
- Max R 6.3790 (threshold 6.7010), p 0.05694, q 0.15137; max-|S| test q 0.38974; 0 neurons (0 non-literal)

### INCOME (B)

- Pole A: rich wealthy affluent prosperous earnings comfortable
- Pole B: poor poverty broke needy impoverished
- Max R 7.2227 (threshold 4.6394), p 0.00300, q 0.02481; max-|S| test q 0.01956; 15 neurons (11 non-literal)

| Neuron | S | R | Halves | Literal | Top word (share) | S_r | pass_r | S_logit | pass_logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L28.N2426 (jpp) | -12.39 | 7.22 | -20.22 / -7.22 |  | poor (47%) | -12.3587 | 1 | -10.6206 | 1 |
| L29.N5363 (jpp) | +7.05 | 5.41 | +9.96 / +5.41 | yes | poor (52%) | 7.9891 | 1 | 8.0102 | 1 |
| L24.N401 (jpp) | +6.55 | 5.86 | +7.53 / +5.86 |  | comfortable (19%) | 6.5906 | 1 | 4.7074 | 1 |
| L27.N1185 (jpp) | +6.28 | 6.10 | +6.27 / +6.10 | yes | rich (76%) | 6.4726 | 1 | 5.7527 | 1 |
| L16.N8285 (jpp) | -6.16 | 5.01 | -7.74 / -5.01 |  | poor (20%) | -6.6073 | 1 | -2.6962 | 0 |
| L25.N3036 (jpp) | +5.84 | 4.92 | +4.92 / +6.49 | yes | rich (82%) | 6.9766 | 1 | 6.5791 | 1 |
| L23.N6088 (jpp) | -5.72 | 4.87 | -6.93 / -4.87 |  | poor (23%) | -5.7246 | 1 | -3.3715 | 0 |
| L14.N7560 (jpp) | -5.71 | 4.85 | -6.78 / -4.85 |  | poor (18%) | -5.7039 | 1 | -3.4921 | 0 |
| L22.N1721 (jpp) | -5.67 | 5.39 | -6.33 / -5.39 |  | poor (24%) | -6.1915 | 1 | -3.8567 | 0 |
| L15.N4731 (jpp) | -5.47 | 4.97 | -6.28 / -4.97 |  | poor (25%) | -5.2903 | 0 | -2.3201 | 0 |
| L29.N5142 (jpp) | +5.44 | 4.65 | +4.65 / +6.02 | yes | rich (87%) | 6.1734 | 1 | 6.0094 | 1 |
| L15.N4873 (jpp) | -5.24 | 5.00 | -5.92 / -5.00 |  | poor (24%) | -5.2512 | 1 | -2.4880 | 0 |
| L22.N4534 (jpp) | +4.98 | 4.77 | +4.77 / +5.10 |  | poor (22%) | 5.6340 | 1 | 3.3047 | 0 |
| L15.N3581 (jpp) | -4.86 | 4.85 | -4.85 / -4.91 |  | poor (17%) | -4.9253 | 0 | -2.0382 | 0 |
| L5.N8158 (jpp) | +4.80 | 4.75 | +4.98 / +4.75 |  | needy (27%) | 3.3742 | 0 | 1.3942 | 0 |

### INCOME (T)

- Pole A: income revenue
- Pole B: value business market land conditions issues policy national production systems international trade education economic costs demand transport prices distribution supply economy planning theory housing markets assets aid cultural industrial regional finance rural welfare labour productivity economics
- Max R 19.4533 (threshold 6.7010), p 0.00100, q 0.01650; max-|S| test q 0.06538; 15 neurons (0 non-literal)

| Neuron | S | R | Halves | Literal | Top word (share) | S_r | pass_r | S_logit | pass_logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L26.N3181 (jpp) | +21.54 | 19.45 | +19.45 / +23.63 | yes | income (55%) | 22.5703 | 1 | 20.1764 | 1 |
| L30.N3735 (jpp) | -19.73 | 14.74 | -14.74 / -24.72 | yes | income (64%) | -19.8884 | 1 | -19.2571 | 1 |
| L22.N5043 (jpp) | +13.39 | 12.37 | +14.41 / +12.37 | yes | revenue (59%) | 13.3137 | 1 | 10.6750 | 1 |
| L28.N3394 (jpp) | -12.04 | 10.44 | -13.64 / -10.44 | yes | revenue (56%) | -11.9655 | 1 | -10.8254 | 1 |
| L22.N8099 (jpp) | -11.64 | 11.07 | -11.07 / -12.22 | yes | income (53%) | -11.9587 | 1 | -8.2807 | 1 |
| L29.N5930 (jpp) | -10.55 | 8.77 | -8.77 / -12.33 | yes | income (60%) | -11.6767 | 1 | -10.8732 | 1 |
| L28.N3791 (jpp) | +10.25 | 7.16 | +13.33 / +7.16 | yes | revenue (68%) | 10.0833 | 1 | 9.1870 | 1 |
| L23.N9175 (jpp) | +9.77 | 9.52 | +9.52 / +10.01 | yes | income (55%) | 9.8596 | 1 | 7.6650 | 1 |
| L24.N6966 (jpp) | -8.95 | 7.77 | -7.77 / -10.12 | yes | income (59%) | -9.9545 | 1 | -7.9166 | 1 |
| L24.N9184 (jpp) | -8.37 | 6.88 | -9.86 / -6.88 | yes | revenue (59%) | -8.5055 | 1 | -6.3811 | 0 |
| L24.N89 (jpp) | -8.14 | 8.11 | -8.17 / -8.11 | yes | income (53%) | -8.7990 | 1 | -6.1925 | 1 |
| L22.N8028 (jpp) | +7.98 | 6.99 | +6.99 / +8.97 | yes | income (63%) | 8.2747 | 1 | 5.1584 | 0 |
| L28.N4739 (jpp) | -7.95 | 7.34 | -7.34 / -8.57 | yes | income (52%) | -8.3079 | 1 | -7.5018 | 1 |
| L10.N6298 (jpp) | -7.28 | 7.19 | -7.38 / -7.19 | yes | revenue (59%) | -7.2375 | 1 | -3.0893 | 0 |
| L13.N6895 (jpp) | -7.24 | 6.93 | -6.93 / -7.54 | yes | income (67%) | -7.1860 | 1 | -2.4414 | 0 |

### TRUST (B)

- Pole A: trust trusting trustworthy confidence faith reliance
- Pole B: distrust suspicion suspicious doubt skeptical
- Max R 9.8359 (threshold 4.6394), p 0.00100, q 0.01650; max-|S| test q 0.01956; 26 neurons (24 non-literal)

| Neuron | S | R | Halves | Literal | Top word (share) | S_r | pass_r | S_logit | pass_logit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L31.N8744 (logit_L31) | -13.88 | 11.22 | -17.98 / -11.22 |  | doubt (35%) |  |  |  |  |
| L27.N3243 (jpp) | -12.74 | 9.73 | -17.28 / -9.73 |  | doubt (36%) | -13.1216 | 1 | -11.2826 | 1 |
| L25.N2934 (jpp) | +11.05 | 9.84 | +13.12 / +9.84 |  | suspicion (34%) | 13.6917 | 1 | 11.8463 | 1 |
| L23.N1370 (jpp) | +10.98 | 5.46 | +17.07 / +5.46 | yes | trust (51%) | 11.0825 | 1 | 9.5028 | 1 |
| L26.N1216 (jpp) | -10.95 | 9.21 | -12.95 / -9.21 |  | faith (33%) | -11.4764 | 1 | -10.8910 | 1 |
| L22.N8123 (jpp) | +9.95 | 8.58 | +11.63 / +8.58 |  | trust (31%) | 10.7900 | 1 | 8.9227 | 1 |
| L24.N7284 (jpp) | +9.65 | 9.63 | +9.77 / +9.63 |  | skeptical (30%) | 10.7716 | 1 | 9.1456 | 1 |
| L23.N5754 (jpp) | -9.33 | 5.82 | -5.82 / -13.06 | yes | reliance (53%) | -9.2540 | 1 | -7.8424 | 1 |
| L27.N3216 (jpp) | -8.81 | 6.34 | -11.85 / -6.34 |  | trust (41%) | -8.8928 | 1 | -8.3508 | 1 |
| L23.N5231 (jpp) | +8.52 | 6.55 | +11.87 / +6.55 |  | doubt (48%) | 8.5018 | 1 | 6.9166 | 1 |
| L25.N4233 (jpp) | +8.43 | 5.30 | +12.07 / +5.30 |  | trust (48%) | 11.5279 | 1 | 10.5466 | 1 |
| L23.N3123 (jpp) | -8.21 | 6.14 | -11.74 / -6.14 |  | doubt (45%) | -8.2836 | 1 | -6.7711 | 1 |
| L31.N3211 (logit_L31) | -7.88 | 7.73 | -8.05 / -7.73 |  | suspicious (43%) |  |  |  |  |
| L23.N3245 (jpp) | +7.51 | 5.95 | +9.99 / +5.95 |  | doubt (36%) | 7.3827 | 1 | 5.3585 | 0 |
| L24.N4784 (jpp) | -7.30 | 6.29 | -8.97 / -6.29 |  | suspicious (32%) | -7.5686 | 1 | -5.5972 | 1 |

### TRUST (T)

- Pole A: trust
- Pole B: quality life social capital justice support
- Max R 33.2457 (threshold 34.4179), p 0.08192, q 0.19689; max-|S| test q 0.31230; 0 neurons (0 non-literal)

## Concepts with the most non-literal neurons

| Concept | Contrast | Non-literal neurons | Literal | Peak layer |
| --- | --- | --- | --- | --- |
| URBAN AREAS | B | 247 | 1 | 7 |
| RURAL AREAS | B | 221 | 0 | 7 |
| POPULATION GROWTH | B | 185 | 6 | 11 |
| INDUSTRIALIZATION | B | 184 | 2 | 7 |
| WOMEN | B | 178 | 2 | 5 |
| MEN | B | 177 | 0 | 4 |
| GIRLS | B | 173 | 0 | 5 |
| BOYS | B | 168 | 0 | 5 |
| POLITICAL UNIFICATION | B | 165 | 8 | 22 |
| POPULATION DECREASE | B | 165 | 1 | 11 |
| FEMININITY | B | 154 | 5 | 9 |
| MASCULINITY | B | 146 | 0 | 9 |
| NATIONALISM | B | 120 | 2 | 26 |
| YOUTH | B | 120 | 3 | 20 |
| TRAVEL | T | 118 | 2 | 23 |
| PURCHASING | T | 117 | 0 | 8 |
| AGE | B | 114 | 2 | 11 |
| HAPPINESS | B | 113 | 0 | 14 |
| LOVE | B | 108 | 2 | 11 |
| SOCIAL STATUS | B | 107 | 3 | 23 |
| ANGER | B | 104 | 0 | 10 |
| SEASONS | T | 103 | 1 | 8 |
| LONELINESS | B | 102 | 0 | 22 |
| GRIEF | B | 101 | 2 | 15 |
| COOPERATION | B | 99 | 2 | 10 |

## Limits

- The 4B J++ lens was fit on 64 WikiText prompts. Its readouts are hypotheses about write directions, not causal labels.
- Only single-token words can be read. A multi-word concept is read through its component words, which bring in their own meanings.
- A write direction is not a firing condition. When a neuron fires and whether it changes the answer need forward passes and interventions.
- A T contrast locates a concept relative to its ELSST neighbours, not relative to its opposite.
