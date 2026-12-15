# Neuron regions: summary

The rules are in the Regions section of `README.md`. A region is a group of neurons that write the same concept axis; it describes write directions, not firing conditions. `gist` is a short label written after reading the automatic name and the end words, and is an interpretation; the formal name is `auto_name`.

## Overview

- Clustered neurons: 7224 (at least one non-literal pair). The 2806 word neurons, with literal pairs only, are not clustered.
- Features: each neuron's S on 563 concepts.
- Cut τ = 0.265, the 99th percentile of |cos| over 200,000 random pairs of lens neurons.
- Regions (≥ 5 neurons): 224, covering 6592 neurons (91%); the largest has 423.
- Stability over 100 concept resamples: 48 stable (≥ 0.75), 79 moderate (0.6–0.75), 97 unstable (< 0.6).
- Ends with the pole words of the top three concepts: both ends 40, plus end only 146, minus end only 36, neither 2.
- R lens: τ = 0.305, 273 regions covering 6181 neurons; ARI between the two full partitions = 0.72.
- By gist, 26 of the 127 stable or moderate regions (348 neurons) have end words that share a spelling or grammatical form rather than a meaning (gist tagged spelling, word form or grammar; for example words starting with col-, plural nouns, -ing forms). Their peak layers are L22–31, and 23 of them peak at L26 or later.

## Stability by region size

| Neurons | Regions | Stable | Moderate | Unstable | Median best R-lens Jaccard |
| --- | --- | --- | --- | --- | --- |
| 5–9 | 80 | 21 | 21 | 38 | 0.83 |
| 10–19 | 58 | 9 | 27 | 22 | 0.77 |
| 20–49 | 54 | 8 | 19 | 27 | 0.73 |
| 50– | 32 | 10 | 12 | 10 | 0.73 |

## By peak layer

| Peak layers | Regions | Stable or moderate | Neurons |
| --- | --- | --- | --- |
| L0–4 | 15 | 5 | 174 |
| L5–11 | 69 | 32 | 3241 |
| L12–19 | 7 | 2 | 82 |
| L20–25 | 85 | 54 | 2344 |
| L26–31 | 48 | 34 | 751 |

## Stable and moderate regions, by size

Layers = 10th–90th percentile (peak). Ends: `both` = both ends carry pole words of the top three concepts; `plus_only` / `minus_only` = one end only.

| Region | Gist | Neurons | Layers | Stability | R lens | Ends | Automatic name | Plus-end words | Minus-end words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R001 | valence: good vs bad | 423 | 5–26 (22) | 0.76 | 0.793 | both | HAPPINESS(+) / ENVIRONMENTAL QUALITY(+) / QUALITY OF LIFE(+) | healthy, wholesome, trustworthy, safe, peaceful | bad, failure, failures, malicious, misery |
| R002 | education, school | 245 | 5–26 (7) | 0.81 | 0.559 | plus_only | EDUCATION[T](+) / DROPPING OUT (EDUCATION)[T](+) / EDUCATIONAL ENVIRONMENT[T](+) | school, educational, education, schooling, schools | cocaine, prostitutes, dead, boss, coke |
| R003 | female vs male | 235 | 3–27 (5) | 0.87 | 0.937 | both | MASCULINITY(−) / FEMININITY(+) / WOMEN(+) | she, woman, women, feminist, female | brothers, masculinity, man, fathers, he |
| R006 | freedom vs control | 175 | 9–28 (10) | 0.61 | 0.625 | minus_only | STATE CONTROL(+) / IMPRISONMENT(+) / CENSORSHIP(+) | dull, boring, strict, conformity, hardness | free, freedom, freed, freedoms, independence |
| R007 | market, commerce | 166 | 6–26 (8) | 0.72 | 0.647 | plus_only | PURCHASING[T](+) / PUBLIC SECTOR(−) / PRIVATE SECTOR(+) | market, sales, selling, markets, prices | disciplinary, nuclear, discipline, ceremonies, disarm |
| R008 | single, alone | 139 | 10–30 (22) | 0.87 | 0.9 | plus_only | SINGLES (LIFESTYLE)[T](+) / LONELINESS(+) / SINGLES (CIVIL STATUS)[T](+) | single, alone, solitary, sole, lone | husbands, grandchildren, speakers, lively, bribery |
| R011 | high vs low status | 119 | 11–29 (22) | 0.64 | 0.795 | both | SOCIAL STATUS(+) / LOW INCOME(−) / WEALTHY PERSONS(+) | high, higher, top, supreme, elite | low, lower, inferior, poor, small |
| R012 | medicine, illness | 116 | 5–27 (7) | 0.74 | 0.702 | plus_only | MEDICAL SCIENCES[T](+) / PATIENTS[T](+) / ILL HEALTH[T](+) | medical, disease, medicine, illness, clinical | vandalism, recycled, economically, quotas, populist |
| R013 | old age | 104 | 7–28 (11) | 0.71 | 0.857 | plus_only | ELDERLY[T](+) / AGE(+) / YOUTH(−) | old, older, elderly, ancient, aged | developing, girls, genital, unchecked, boys |
| R014 | absence, lack | 91 | 15–30 (22) | 0.62 | 0.556 | minus_only | ATTENDANCE(+) / FURNISHED ACCOMMODATION(+) / MEMORY(+) | hooked, realistic, increases, increase, wed | absence, absent, lack, omission, neglect |
| R015 | local vs global | 89 | 7–27 (9) | 0.64 | 0.835 | minus_only | NATIONALISM(+) / INTERNATIONALISM(−) / GLOBALIZATION(−) | county, sunday, civic, legislative, militia | global, worldwide, world, international, globalization |
| R016 | sea, shipping | 86 | 5–20 (7) | 0.80 | 0.713 | both | MARINE ACCIDENTS[T](+) / MARINE TRAFFIC[T](+) / SEAS[T](+) | marine, ocean, sea, naval, ship | squash, road, roads, underground, grassroots |
| R017 | work, employment | 86 | 5–29 (7) | 0.81 | 0.83 | plus_only | LABOUR AND EMPLOYMENT[T](+) / ACCIDENTS AT WORK[T](+) / RETIREMENT(−) | work, job, workplace, jobs, workers | invasion, cousins, litter, cousin, vulnerability |
| R018 | goals, objectives | 84 | 12–27 (22) | 0.79 | 0.92 | plus_only | OBJECTIVES[T](+) / EDUCATIONAL OBJECTIVES[T](+) / PUNISHMENT OBJECTIVES[T](+) | goal, goals, targets, aims, objectives | rock, river, irregular, cafes, earth |
| R019 | death | 80 | 5–29 (9) | 0.68 | 0.686 | plus_only | DEATH(+) / IMMORTALITY(−) / GRIEF(+) | death, deaths, dead, dying, died | shift, federation, balancing, harmony, balanced |
| R022 | food, nutrition | 75 | 5–28 (7) | 0.80 | 0.74 | plus_only | FOOD AND NUTRITION[T](+) / FAMINE[T](+) / HEALTHY EATING[T](+) | food, nutrition, nutritional, dietary, diet | laser, crystal, telephone, police, vandalism |
| R023 | partner, cooperation | 69 | 8–27 (22) | 0.69 | 0.705 | plus_only | PARTNER'S EMPLOYMENT[T](+) / COOPERATION(+) / PARTNER'S AGE[T](+) | partner, partners, partnership, partnerships, partnered | missiles, bias, displacement, root, mass |
| R025 | science, research | 66 | 5–24 (7) | 0.67 | 0.7 | both | SCIENTIFIC RESEARCH[T](+) / MATHEMATICS[T](+) / RESEARCH FACILITIES[T](+) | scientific, science, scientists, physics, sciences | owners, enforcement, loyal, militia, caravan |
| R028 | saving, preservation | 57 | 20–30 (26) | 0.74 | 0.914 | minus_only | CONSUMPTION(+) / SAVINGS(−) / DEBTS(+) | dope, fair, rise, aggression, vulnerable | save, saved, saving, savings, storage |
| R029 | help, support | 56 | 9–29 (22) | 0.83 | 0.912 | plus_only | SOCIAL SUPPORT(+) / FINANCIAL SUPPORT[T](+) / STATE AID[T](+) | help, support, helping, assistance, aid | forecasting, consuming, bone, conquest, disciplinary |
| R031 | sound, listening | 55 | 5–25 (6) | 0.87 | 0.821 | both | LISTENING TO MUSIC[T](+) / RADIO LISTENING[T](+) / AUDIO EQUIPMENT[T](+) | sound, audio, acoustic, hearing, music | photographic, photography, viewing, eye, cancer |
| R032 | electricity, mixed with elect- words (spelling) | 51 | 5–27 (26) | 0.67 | 0.788 | plus_only | ELECTRICAL ENERGY CONSUMPTION[T](+) / ELECTRIC POWER SUPPLY[T](+) / ELECTRIC LIGHTING[T](+) | electrical, electric, electricity, electoral, electronic | liver, marriages, feudal, racial, medieval |
| R033 | private ownership | 49 | 13–29 (21) | 0.65 | 0.49 | plus_only | PRIVATE OWNERSHIP(+) / PUBLIC OWNERSHIP(−) / PRIVATIZATION(+) | private, ownership, owned, privately, own | survivors, deportation, stress, famine, festivals |
| R034 | peace vs aggression | 49 | 5–28 (10) | 0.70 | 0.815 | both | PACIFISM(+) / AGGRESSIVENESS(−) / ANGER(−) | peace, peaceful, tranquil, calm, serene | aggressive, harsh, bold, dense, hard |
| R035 | tradition | 49 | 18–30 (22) | 0.75 | 0.821 | minus_only | INNOVATION(+) / ORTHODOXY(−) / MODERNIZATION(+) | underground, volunteer, atheist, contaminated, administrators | traditional, conventional, tradition, traditions, standard |
| R037 | online, digital | 45 | 6–24 (21) | 0.75 | 0.875 | plus_only | DIGITAL GAMES[T](+) / ONLINE BANKING[T](+) / ONLINE SOCIAL NETWORKS[T](+) | online, digital, internet, computer, electronic | manslaughter, tooth, brutality, gag, patriotism |
| R038 | creativity, innovation | 44 | 11–29 (23) | 0.61 | 0.66 | plus_only | CREATIVITY(+) / INNOVATION(+) / CREATIVITY[T](+) | creative, creativity, innovation, innovative, innovations | terminal, terminals, pension, uniform, duty |
| R040 | religion | 38 | 5–26 (5) | 0.90 | 0.868 | plus_only | FAITH SCHOOLS[T](+) / RELIGIOUS BUILDINGS[T](+) / PREDESTINATION[T](−) | religious, religion, church, prayer, churches | speed, laboratory, freelancer, freeze, intelligence |
| R042 | language | 34 | 6–25 (22) | 0.73 | 0.941 | plus_only | LANGUAGES[T](+) / READING SKILLS[T](−) / SECOND LANGUAGES[T](+) | language, languages, linguistic, tongue, vocabulary | lighting, peer, fired, camping, stalking |
| R043 | chance, luck | 34 | 3–26 (2) | 0.69 | 0.735 | plus_only | LUCK[T](+) / LUCK(+) / PREDESTINATION[T](+) | random, chance, probability, luck, lucky | militant, contempt, boycott, mourning, executive |
| R044 | automation, machines | 34 | 5–26 (9) | 0.66 | 0.629 | plus_only | ATMS[T](+) / DIGITAL GAMES[T](+) / ARTIFICIAL INTELLIGENCE[T](+) | automated, automatic, automation, machine, machines | camp, multicultural, drinking, smuggling, musicians |
| R045 | plural vs singular nouns (grammar) | 34 | 26–31 (31) | 0.89 | 0.941 | neither | ENDOCRINE DISORDERS[T](+) / UROGENITAL DISORDERS[T](+) / THERMAL INSULATION[T](−) | channels, fields, schools, markets, rooms | unit, package, job, site, contract |
| R051 | -al/-ic adjectives of fields: economic, political… (word form) | 32 | 23–31 (31) | 0.81 | 0.735 | plus_only | POLITICAL, SOCIAL AND ECONOMIC ISSUES[T](+) / MEDIEVAL HISTORY[T](−) / WOMEN'S RIGHTS[T](−) | economic, political, mathematical, cultural, chemical | ups, sentences, viruses, indebted, disgust |
| R055 | users, patients, customers | 29 | 22–31 (22) | 0.98 | 1.0 | minus_only | ECONOMIC, SOCIAL AND CULTURAL RIGHTS[T](+) / CUSTOMERS[T](−) / WOMEN[T](−) | presidency, parental, academic, marital, prenatal | users, patients, students, customers, consumers |
| R057 | test, trial | 28 | 8–25 (24) | 0.66 | 0.964 | plus_only | TESTS[T](+) / BREATHALYSER TESTING[T](+) / ANIMAL TESTING[T](+) | test, testing, tests, trial, trials | deputies, revenue, ceasefire, secular, membership |
| R058 | monarchy | 28 | 7–30 (26) | 0.62 | 0.679 | plus_only | REPUBLIC(−) / MONARCHY(+) / MONARCHY[T](+) | royal, king, queen, monarch, crown | prescription, prescriptions, preservation, reps, preschool |
| R059 | tax, mixed with -ax words (spelling) | 28 | 23–30 (26) | 0.64 | 0.964 | plus_only | TAXATION[T](+) / HUNTING[T](+) / EXPLOITATION(+) | tax, taxes, taxation, fox, fax | secret, pregnancy, comfort, humanitarian, snap |
| R064 | equality | 26 | 13–27 (22) | 0.64 | 0.655 | plus_only | INCOME DISTRIBUTION(+) / SOCIAL INEQUALITY(−) / EQUAL OPPORTUNITY(+) | equal, equality, equitable, equity, evenly | dedicated, collaboration, ships, union, lakes |
| R066 | military | 25 | 5–28 (7) | 0.86 | 0.96 | plus_only | ARMED FORCES[T](+) / MILITARY SERVICE[T](+) / MILITARISM(+) | military, army, soldiers, armies, militia | fossil, economists, vegan, pollution, skating |
| R067 | trust vs suspicion | 25 | 21–29 (22) | 0.68 | 1.0 | both | TRUST(+) / INTERPERSONAL TRUST(+) / TRUST IN GOVERNMENT(+) | trust, trusts, trusting, trustworthy, confidence | suspicious, doubt, suspended, suspension, suspicion |
| R070 | air transport | 23 | 5–26 (5) | 0.63 | 0.407 | both | AIR TRANSPORT[T](+) / DRONES[T](+) / BREATHALYSER TESTING[T](+) | air, aviation, aircraft, flying, airlines | river, rivers, dissolution, adultery, water |
| R074 | fear, anxiety | 22 | 22–31 (31) | 0.66 | 0.875 | plus_only | FEAR(+) / ANXIETY(+) / POSTNATAL DEPRESSION[T](−) | fear, worry, worried, afraid, fearful | gum, summer, resilient, defects, background |
| R076 | understanding, knowledge | 22 | 20–24 (22) | 0.61 | 0.955 | plus_only | COMPREHENSION(+) / KNOWLEDGE (AWARENESS)(+) / CONFUSION(−) | understanding, understand, comprehend, comprehension, knowledge | hidden, camps, neglected, secrecy, secretive |
| R077 | risk, danger | 22 | 20–28 (22) | 0.73 | 0.909 | plus_only | RISK(+) / RESILIENCE(−) / RHYTHM METHOD (BIRTH CONTROL)[T](+) | risk, risks, risky, danger, hazards | ghosts, store, cheer, stores, forgotten |
| R078 | slavery, mixed with sl- words (spelling) | 22 | 25–30 (26) | 0.78 | 0.909 | plus_only | SLAVERY(+) / OBESITY(−) / ECONOMIC GROWTH(−) | slave, slavery, slaves, slipped, slim | crown, cheer, kits, competitive, fearless |
| R079 | ethnicity, race | 21 | 5–23 (5) | 0.67 | 0.818 | plus_only | ETHNIC GROUPS[T](+) / ETHNIC MINORITIES[T](+) / CULTURAL PLURALISM(+) | ethnic, racial, ethnicity, racism, racist | golf, idle, recover, inns, utilities |
| R080 | renting | 21 | 20–31 (29) | 0.67 | 0.905 | plus_only | RENTED ACCOMMODATION(+) / HOME OWNERSHIP(−) / LEASES[T](+) | rent, tenant, rents, renting, tenants | brain, cerebral, crossings, innovation, pin |
| R085 | sharing, shares, mixed with sh- words (spelling) | 20 | 23–29 (26) | 0.73 | 0.704 | plus_only | SHARES[T](+) / HOME SHARING[T](+) / ELECTRONIC MAIL[T](−) | share, shares, sharing, shared, shore | cold, meth, winter, roman, ecstasy |
| R086 | focus, attention | 20 | 21–28 (23) | 0.76 | 0.952 | plus_only | CONCENTRATION(+) / MONOPOLIES(+) / FEDERALISM(−) | focus, focused, concentrate, attention, concentrated | clash, harmless, rate, home, truth |
| R088 | acceptance, tolerance | 19 | 21–28 (22) | 0.84 | 0.9 | plus_only | TOLERANCE(+) / PREJUDICE(−) / SOCIAL EXCLUSION(−) | acceptance, accepting, accepted, reject, recipient | kits, roma, redundancy, disturbances, flying |
| R089 | time | 19 | 6–21 (9) | 0.74 | 0.65 | plus_only | TIME[T](+) / MEDIEVAL HISTORY[T](+) / RETIREMENT AGE[T](+) | time, period, duration, year, calendars | area, regional, areas, higher, routes |
| R090 | evaluation, assessment | 19 | 22–28 (24) | 0.81 | 0.947 | both | EVALUATION[T](+) / EDUCATIONAL ASSESSMENT[T](+) / JOB EVALUATION[T](+) | evaluation, assessment, appraisal, rating, judgments | vision, cousin, border, fox, recession |
| R091 | youth | 19 | 19–31 (19) | 0.61 | 0.8 | minus_only | AGE(+) / YOUTH(−) / JUVENILE DETENTION FACILITIES[T](−) | voters, size, freeze, voter, tumble | young, youth, youthful, younger, youths |
| R094 | retirement, withdrawal, mixed with ret- words (spelling) | 19 | 22–31 (26) | 0.61 | 0.95 | plus_only | RETIREMENT(+) / RETIREMENT[T](+) / RETIREMENT AGE[T](+) | retirement, retire, retired, withdraw, withdrawal | native, streaming, cargo, natives, liberties |
| R096 | infectious disease | 18 | 4–26 (6) | 0.62 | 0.636 | plus_only | BACTERIAL AND VIRUS DISEASES[T](+) / ILL HEALTH[T](+) / HEALTH(−) | infectious, virus, infections, viruses, contagious | retire, retirement, compensation, retired, weight |
| R099 | group, team | 17 | 7–26 (6) | 0.67 | 0.765 | plus_only | DISCUSSION GROUPS[T](+) / ETHNIC GROUPS[T](+) / ENVIRONMENTAL MOVEMENTS[T](+) | group, groups, grouping, team, collective | careers, heaven, commons, floors, curriculum |
| R101 | staff, employees | 16 | 21–28 (21) | 0.61 | 1.0 | plus_only | PERSONNEL POLICY[T](+) / EMPLOYEES(+) / EMPLOYERS(−) | staff, personnel, employees, employee, workers | clients, diseases, churches, landlord, capitalist |
| R103 | consumption | 15 | 22–31 (30) | 0.61 | 0.8 | plus_only | CONSUMPTION(+) / ENERGY CONSUMPTION[T](+) / CONSUMER ACTION[T](+) | consumption, consumer, consume, consuming, consumers | airport, lords, biology, mercy, prison |
| R105 | animals | 15 | 7–28 (9) | 0.74 | 0.867 | plus_only | HUNTING[T](+) / ANIMAL TESTING[T](+) / ANIMAL BREEDING[T](+) | animal, animals, rabbits, deer, dogs | doctors, manpower, roman, sms, doctor |
| R107 | home, housing, mixed with hom- words (spelling) | 15 | 24–29 (26) | 0.69 | 0.533 | both | DOMESTIC TRADE[T](+) / HOMOSEXUALITY[T](+) / DOMESTIC VIOLENCE[T](+) | home, homogeneous, homes, house, houses | bulk, success, river, chemical, conflict |
| R109 | communism vs royalty | 14 | 2–16 (2) | 0.73 | 0.353 | both | COMMUNISM(+) / CAPITALISM(−) / MONARCHY(−) | communist, soviet, socialist, marxism, communism | royal, court, courts, kingdom, locks |
| R110 | environment, pollution | 14 | 5–23 (5) | 0.63 | 0.533 | both | ENVIRONMENTAL MOVEMENTS[T](+) / POLLUTION(+) / ENVIRONMENTAL QUALITY(−) | environmental, ecological, pollution, polluted, ecology | army, soldiers, flop, armies, nus |
| R111 | duty, obligation | 14 | 9–26 (21) | 0.74 | 0.857 | plus_only | OBLIGATIONS[T](+) / RESPONSIBILITY(+) / DEBTS(+) | duty, duties, obligations, responsibilities, responsibility | radical, disruptive, diagnostic, projection, processed |
| R112 | dance, music | 14 | 5–28 (23) | 0.65 | 0.5 | plus_only | DANCE[T](+) / LISTENING TO MUSIC[T](+) / AUDIO EQUIPMENT[T](+) | dance, dancing, ballet, music, rhythm | investment, bias, terminal, press, trial |
| R113 | forecasting, future | 14 | 7–27 (7) | 0.65 | 0.933 | plus_only | FORECASTING[T](+) / WEATHER FORECASTING[T](+) / FREE WILL(−) | prediction, forecasting, forecasts, future, planning | abuses, shame, charitable, privileges, complaints |
| R114 | debt, borrowing | 13 | 2–29 (2) | 0.79 | 0.769 | plus_only | DEBTS(+) / SAVINGS(−) / PROFITS(−) | borrowing, debt, loans, indebted, debts | prostate, tropical, cancer, squash, snap |
| R116 | majority, mainstream | 13 | 17–24 (22) | 0.74 | 1.0 | minus_only | MINORITY GROUPS(+) / MONOPOLIES(−) / PRIMARY EDUCATION[T](−) | liberties, bird, hardware, roma, raw | main, predominant, primary, majority, major |
| R119 | weight, obesity | 13 | 23–29 (24) | 0.77 | 0.769 | plus_only | OBESITY(+) / RIGHT TO PROPERTY[T](+) / HEALTHY EATING[T](−) | weight, overweight, heavy, obesity, obese | folklore, myths, bed, rents, bachelor |
| R120 | life, living | 13 | 23–29 (26) | 0.90 | 1.0 | minus_only | DEATH(+) / HAPPINESS[T](+) / LIFESTYLES[T](−) | ports, bonding, binary, rays, accomplishment | live, living, life, alive, lifestyle |
| R121 | participation | 13 | 23–28 (23) | 0.92 | 1.0 | plus_only | PARTICIPATION(+) / POLITICAL PARTICIPATION(+) / POLITICAL INTEREST(+) | participation, participate, involvement, involved, part | admiration, root, contraction, reproduction, estimation |
| R122 | attendance, mixed with att- words (spelling) | 13 | 26–30 (28) | 0.70 | 1.0 | plus_only | ATTENDANCE(+) / EDUCATIONAL ATTENDANCE[T](+) / ACHIEVEMENT[T](+) | attend, attending, attended, attendance, attitude | reserves, helmets, motor, virgin, glut |
| R123 | celebration | 12 | 5–25 (2) | 0.73 | 0.632 | plus_only | ANNIVERSARIES[T](+) / WEDDINGS[T](+) / HAPPINESS[T](+) | celebration, celebrations, anniversary, birthdays, holiday | disadvantage, remote, physics, lower, drop |
| R126 | skill | 12 | 11–25 (20) | 0.71 | 1.0 | plus_only | SKILLED WORKERS(+) / UNSKILLED WORKERS(−) / ABILITY[T](+) | skill, skilled, skills, talent, expert | crowded, earth, congestion, index, constituents |
| R131 | progress | 12 | 23–28 (24) | 0.69 | 0.833 | plus_only | PROGRESS(+) / CONSERVATISM(−) / MODERNIZATION(+) | progress, advance, advanced, advancement, progressive | smack, snap, lottery, absentee, collectors |
| R132 | -ing gerunds (grammar) | 12 | 25–31 (31) | 0.90 | 0.917 | neither | GAMBLING[T](+) / FINANCING[T](+) / PURCHASING[T](+) | testing, shooting, voting, tagging, publishing | processed, tests, examinations, transmitted, psychologists |
| R133 | oil, fossil fuel | 11 | 5–27 (5) | 0.66 | 0.455 | plus_only | RENEWABLE ENERGY(−) / NON-RENEWABLE ENERGY(+) / ENERGY SUPPLY[T](+) | oil, petroleum, oils, petrol, gasoline | child, martial, uniform, toddler, circumcision |
| R135 | distribution, division | 11 | 9–24 (21) | 0.69 | 0.917 | plus_only | INCOME DISTRIBUTION[T](+) / POLITICAL UNIFICATION(−) / RELATIONSHIP BREAKDOWN(+) | distribution, redistribution, split, partition, division | collar, boarding, native, interviewing, warsaw |
| R136 | fatigue | 11 | 21–30 (23) | 0.75 | 0.833 | plus_only | FATIGUE (PHYSIOLOGY)(+) / WORK-LIFE BALANCE(−) / BOREDOM(+) | exhaustion, fatigue, exhausted, tired, fat | reconstruction, crime, index, hostage, village |
| R137 | abundance | 11 | 22–27 (23) | 0.67 | 1.0 | minus_only | FAMINE(+) / SHORTAGES(+) / FOOD INSECURITY(+) | struggle, feud, arson, online, mail | plenty, abundant, abundance, excess, quantity |
| R139 | colonialism, mixed with col- words: colonial, college… (spelling) | 11 | 25–30 (26) | 0.89 | 0.909 | minus_only | DECOLONIZATION(+) / COOPERATION[T](−) / COOPERATION(−) | mobility, climbing, scales, fire, lifts | colonial, colonies, colonization, collar, college |
| R140 | tax, revenue | 10 | 4–18 (8) | 0.68 | 0.727 | plus_only | TAXATION[T](+) / INCOME DISTRIBUTION[T](+) / OBLIGATIONS[T](+) | tax, taxes, taxation, fiscal, income | cardiac, clinical, oxygen, cerebral, bottle |
| R141 | management, leadership | 10 | 4–25 (7) | 0.63 | 0.5 | minus_only | MANUAL WORKERS(+) / OPPOSITION PARTIES(+) / PERSONNEL POLICY[T](−) | communities, community, consumers, holocaust, neighbourhood | leadership, management, administration, administrative, managerial |
| R142 | surveillance, monitoring | 10 | 5–26 (22) | 0.70 | 1.0 | minus_only | AUTONOMY AT WORK(+) / RIGHT TO PRIVACY(+) / TOTALITARIANISM(−) | fictional, offensive, romantic, humble, dry | monitoring, monitored, surveillance, supervision, oversight |
| R143 | practical, real | 10 | 20–29 (22) | 0.64 | 0.727 | minus_only | IDEALISM(+) / FICTION(+) / DISINFORMATION(+) | educated, remorse, sovereign, underage, stolen | practical, pragmatic, practice, real, practitioners |
| R144 | role, duties, mixed with rol- words (spelling) | 10 | 22–27 (22) | 0.85 | 1.0 | minus_only | ONLINE SOCIAL NETWORKS[T](+) / SOCIAL NETWORKS[T](+) / SOCIAL MOBILITY[T](+) | www, press, borrowing, hooked, fragmented | role, roles, rolls, responsibilities, roller |
| R145 | nuclear, physics | 9 | 5–28 (7) | 0.65 | 1.0 | both | NUCLEAR PHYSICS[T](+) / NUCLEAR ENERGY[T](+) / CHEMICALS[T](+) | radioactive, nuclear, radiation, atomic, chemical | horse, traffic, street, horses, debt |
| R146 | mental, psychological | 9 | 5–27 (22) | 0.68 | 1.0 | plus_only | COGNITIVE PROCESSES[T](+) / MENTALLY ILL[T](+) / EMOTIONAL STATES[T](+) | mental, psychological, mentally, psychologically, psychology | republican, militia, republic, cell, streets |
| R149 | anger, mixed with eng- words (spelling) | 9 | 23–31 (29) | 0.92 | 1.0 | plus_only | ANGER(+) / POSTNATAL DEPRESSION[T](−) / APATHY(−) | anger, angry, engagement, rage, engaged | bach, forest, transactions, taxation, education |
| R156 | activity, active | 8 | 24–27 (26) | 0.90 | 1.0 | plus_only | ECONOMIC ACTIVITY[T](+) / LEISURE TIME ACTIVITIES[T](+) / FATIGUE (PHYSIOLOGY)(−) | active, activity, inactive, activities, activism | balance, tribal, library, dogs, witnesses |
| R157 | assessment nouns: -tion/-ment | 8 | 25–31 (31) | 0.84 | 1.0 | plus_only | EVALUATION[T](+) / FORECASTING[T](+) / COOPERATION[T](+) | evaluation, estimation, assignment, assessment, prediction | liberties, divorced, recover, disasters, recipients |
| R158 | regulation, mixed with reg- words (spelling) | 8 | 25–30 (30) | 0.94 | 1.0 | plus_only | STATE CONTROL(+) / FULL-TIME EMPLOYMENT(+) / PROGRESS(−) | regulation, regulators, regulated, regeneration, regression | missionary, kidnapping, sacked, cloth, beams |
| R162 | visual, image | 7 | 20–24 (22) | 0.61 | 0.875 | plus_only | GRAPHIC AND AUDIO-VISUAL ARTS EDUCATION[T](+) / VISUAL ARTS[T](+) / STREAMING (MEDIA)[T](+) | visual, graphic, visually, image, video | habitual, healthy, guidance, hygiene, guest |
| R163 | office, mixed with off- words (spelling) | 7 | 23–30 (27) | 0.72 | 0.875 | plus_only | OFFICE BUILDINGS[T](+) / POST OFFICES[T](+) / MANUAL WORKERS(−) | office, offices, off, official, offs | dimensional, bacterial, cardiovascular, data, singles |
| R166 | traits, characteristics | 7 | 22–26 (22) | 0.69 | 1.0 | plus_only | PERSONALITY TRAITS[T](+) / RIGHT TO PROPERTY[T](+) / LOCUS OF CONTROL[T](−) | characteristics, properties, traits, property, qualities | terminal, terminals, distance, blind, blackmail |
| R167 | school, church, court, hospital… | 7 | 24–31 (30) | 0.64 | 0.714 | plus_only | EDUCATIONAL INSTITUTION BUDGETS[T](+) / EDUCATIONAL LABORATORIES[T](+) / EDUCATIONAL INCOME[T](+) | school, church, court, hospital, university | cov, regions, atheists, pest, mortal |
| R168 | leadership, mixed with lea- words (spelling) | 7 | 25–29 (28) | 0.72 | 1.0 | plus_only | POLITICAL LEADERS[T](+) / LEASES[T](+) / LOCUS OF CONTROL[T](−) | leaders, leadership, lease, leases, trails | adore, hitch, sickness, involuntary, retire |
| R172 | waste | 6 | 3–24 (3) | 0.66 | 0.833 | both | WASTE DISPOSAL AND HANDLING[T](+) / WASTE COLLECTION[T](+) / ENVIRONMENTAL QUALITY(−) | waste, junk, disposal, wastes, litter | intimacy, broadband, tapping, networks, tension |
| R173 | mobile, phone | 6 | 15–31 (26) | 0.81 | 0.833 | plus_only | MOBILE PHONES[T](+) / MOBILE PHONE NETWORKS[T](+) / SOCIAL MOBILITY[T](+) | mobile, moving, mobility, cell, phone | wrestling, lsd, dams, flour, humanities |
| R179 | audience, viewers | 6 | 20–26 (24) | 0.73 | 0.833 | plus_only | AUDIENCES[T](+) / TELEVISION VIEWING[T](+) / RADIO LISTENING[T](+) | viewers, readers, audience, audiences, watching | joint, union, camp, cycling, camps |
| R180 | right vs wrong | 6 | 21–22 (22) | 0.62 | 0.667 | plus_only | RIGHT TO PROPERTY[T](+) / MORAL CONCEPTS[T](+) / TRADE UNION RIGHTS[T](+) | correct, wrong, right, accurate, rights | transition, fiscal, finite, supreme, seas |
| R181 | choice | 6 | 21–28 (21) | 0.84 | 1.0 | plus_only | FREEDOM OF RESIDENCE[T](+) / FORCED MIGRATION(−) / INTERNATIONAL RECRUITMENT[T](−) | choice, selection, choose, chosen, choices | tobacco, smoking, harmless, occupancy, sms |
| R182 | sign, contract | 6 | 23–30 (22) | 0.80 | 0.833 | plus_only | NON-VERBAL LANGUAGE[T](+) / CONFERENCES[T](+) / INDUSTRIES[T](−) | sign, signing, signs, contract, contracts | illicit, vitamin, camps, obedience, paternal |
| R183 | standards | 6 | 23–29 (24) | 0.72 | 1.0 | plus_only | STANDARD OF LIVING[T](+) / FULL-TIME EMPLOYMENT(+) / HAPPINESS[T](−) | standard, standards, std, standardized, norms | glut, quit, fragile, buildup, luck |
| R184 | central | 6 | 22–27 (22) | 0.94 | 1.0 | minus_only | UNITARY STATE(−) / FEDERALISM(+) / DECENTRALIZATION(+) | ten, fate, seas, spouses, organs | centres, central, centralized, middle, heart |
| R185 | reading, literacy | 6 | 24–29 (24) | 0.78 | 1.0 | plus_only | LITERACY(+) / LANGUAGE SKILLS[T](−) / READING SKILLS[T](+) | reading, readers, writing, book, literary | tumble, breeding, acoustic, housed, prices |
| R186 | masters, dominance | 6 | 24–29 (24) | 0.88 | 1.0 | plus_only | SLAVERY(+) / RENTED ACCOMMODATION(−) / EMPLOYERS(+) | masters, slave, proficient, slaves, dominant | medication, medicinal, exchange, finite, medications |
| R190 | prison | 5 | 6–25 (5) | 0.76 | 0.5 | both | IMPRISONMENT(+) / CRIMINALS[T](+) / WEALTH(−) | prison, prisoner, prisoners, jail, inmates | guidance, trails, paths, skiing, suburbs |
| R192 | psychiatric illness | 5 | 5–23 (5) | 0.64 | 0.5 | plus_only | MENTAL DISORDERS[T](+) / MENTALLY ILL[T](+) / COGNITIVE PROCESSES[T](+) | mental, psychiatric, psychosis, mentally, psychiatry | speed, trade, fossil, vehicle, reproduction |
| R194 | cars | 5 | 12–26 (7) | 0.86 | 0.8 | both | ROAD ACCIDENTS[T](+) / AUTONOMOUS VEHICLES[T](+) / MOBILE PHONES[T](+) | car, cars, vehicle, vehicles, automobiles | chest, scientific, bowel, flour, pest |
| R200 | ethics, morality | 5 | 15–27 (23) | 0.62 | 1.0 | both | ETHICS[T](+) / EXPLOITATION(−) / FEAR(−) | ethical, moral, ethics, ethic, unethical | coordination, calendars, terrified, tropical, blended |
| R202 | first vs second | 5 | 18–26 (18) | 0.67 | 0.4 | both | PRIMARY EDUCATION[T](+) / PRE-PRIMARY EDUCATION[T](+) / POST-SECONDARY NON-TERTIARY EDUCATION[T](−) | first, early, premature, primary, initiation | secondary, second, post, right, after |
| R205 | empire, mixed with imp- words (spelling) | 5 | 23–29 (29) | 0.60 | 0.8 | plus_only | IMPERIALISM(+) / DECOLONIZATION(−) / IRREGULAR MIGRANTS[T](+) | imperial, imperialism, empire, imaginary, impairment | guard, guest, pin, robbery, inquiry |
| R208 | vulnerability | 5 | 22–29 (22) | 0.73 | 1.0 | minus_only | RESILIENCE(+) / DISADVANTAGED GROUPS(−) / VOTING[T](−) | saliva, satellites, satellite, revolution, communist | vulnerability, vulnerable, fragile, precarious, insecure |
| R209 | memory | 5 | 22–27 (23) | 0.74 | 0.833 | plus_only | MEMORY(+) / RECYCLING[T](+) / PROBLEM SOLVING[T](−) | recall, remember, remembered, memory, forget | gap, proposals, insurance, chemical, apps |
| R210 | intelligence | 5 | 23–28 (22) | 0.80 | 0.833 | plus_only | INTELLIGENCE(+) / IMMERSIVE TECHNOLOGY[T](−) / FEAR(−) | smart, intelligent, intelligence, clever, intellectual | cancer, rock, flag, involuntary, flags |
| R211 | virus, mixed with vi- words (spelling) | 5 | 23–30 (23) | 0.68 | 0.6 | plus_only | BACTERIAL AND VIRUS DISEASES[T](+) / VOTING[T](+) / VEGETARIANISM(+) | virus, viral, viruses, virgin, virtual | incompetent, proficient, insulation, autonomy, qualified |
| R212 | courage | 5 | 23–28 (23) | 0.68 | 1.0 | minus_only | FEAR(+) / RISK(−) / PACIFISM(+) | equilibrium, drug, indebted, infectious, estate | bold, courage, brave, courageous, fearless |
| R213 | height: high/low | 5 | 24–26 (26) | 0.79 | 1.0 | plus_only | VASCULAR DISEASES[T](+) / PARTICLE PHYSICS[T](+) / SOCIAL STATUS(−) | high, low, higher, lower, height | snap, solid, reserves, mineral, sheep |
| R216 | graduation, mixed with grad- words (spelling) | 5 | 24–29 (26) | 0.74 | 1.0 | minus_only | DROPPING OUT (EDUCATION)(+) / CONSERVATISM(+) / TRANSITION ECONOMIES[T](−) | excited, affair, kingdom, skepticism, plants | graduated, graduate, graduation, grade, graduates |
| R217 | pain | 5 | 24–30 (24) | 0.87 | 0.833 | plus_only | PAIN(+) / HAPPINESS[T](+) / PSYCHOLOGICAL WELL-BEING(−) | pain, painful, agony, ache, hurt | harmony, atlantic, literature, seeds, river |
| R218 | measurement, mixed with mea- words (spelling) | 5 | 25–31 (31) | 0.98 | 1.0 | minus_only | JOB EVALUATION[T](+) / SEASONS[T](+) / VELOCITY[T](+) | litigation, insomnia, rehabilitation, territorial, rehab | measurement, measurements, measures, measles, meat |
| R219 | card, mixed with car- words (spelling) | 5 | 25–28 (25) | 0.70 | 0.8 | plus_only | CREDIT CARD USE[T](+) / MONOPOLIES(+) / INSOLVENCIES(+) | card, cards, cardiac, cardiovascular, cartel | mould, smell, treated, republic, tunnel |
| R220 | words starting with rec-: recycling, recruitment… (spelling) | 5 | 26–30 (26) | 0.84 | 0.833 | plus_only | RECYCLING[T](+) / DISMISSAL(−) / ECONOMIC GROWTH(−) | recurrence, recruitment, recycling, recycled, recession | clash, inspection, rail, pigs, travellers |
| R221 | words starting with pla-: plan, plant, plastic (spelling) | 5 | 26–30 (26) | 0.93 | 1.0 | plus_only | PHYTOGEOGRAPHY[T](+) / PHYTOPATHOLOGY[T](+) / VEGETARIANISM(+) | plans, planning, planned, plant, plants | legitimacy, immune, infections, magic, bias |
| R222 | words starting with al-: alcohol, alarm… (spelling) | 5 | 26–30 (26) | 0.80 | 1.0 | both | NEUTRALITY(+) / ASSISTANCE ALARM SYSTEMS[T](−) / ALCOHOLISM[T](−) | fire, civil, devils, martial, persecution | alcohol, alarm, alarms, alloys, alzheimer |
| R223 | messages, communication, mixed with mes-/mas- words (spelling) | 5 | 26–29 (26) | 0.96 | 1.0 | plus_only | ELECTRONIC MESSAGING[T](+) / NON-VERBAL LANGUAGE[T](−) / CONFERENCES[T](−) | messages, messaging, massage, measurement, sms | heat, circuit, volunteer, deprived, deprivation |
| R224 | words starting with o-: ocean, office… (spelling) | 5 | 29–31 (31) | 0.92 | 1.0 | minus_only | INTERNET ADVERTISING[T](+) / AGE(+) / IMMORTALITY(+) | ocean, office, optical, opinion, oil | large, way, small, good, number |

The 97 unstable regions are listed in `regions.csv` only, without a gist.

## Examples

### L22.N977 → R001: valence: good vs bad

- Automatic name: HAPPINESS(+) / ENVIRONMENTAL QUALITY(+) / QUALITY OF LIFE(+); domain: EMOTIONAL STATES; ENVIRONMENT; WELL-BEING (SOCIETY)
- 423 neurons (22 in layer 31), layers 1–31, core 5–26, peak L22; 230 with orientation −1
- Stability 0.756, best R-lens Jaccard 0.793, mean |cos| 0.482, ends both
- Top 10 concepts (loading): HAPPINESS(+3.36); ENVIRONMENTAL QUALITY(+3.36); QUALITY OF LIFE(+3.32); ANGER(-3.24); JOB SATISFACTION(+3.24); POLLUTION(-3.23); SATISFACTION(+3.21); DEPRESSION(-3.18); AGGRESSIVENESS(-3.17); PSYCHOLOGICAL WELL-BEING(+3.03)
- Plus-end words: healthy, wholesome, trustworthy, safe, peaceful, serene, harmony, comfortable
- Minus-end words: bad, failure, failures, malicious, misery, poisoning, misuse, miserable

| Neuron | Orientation | \|cos\| to axis | Atlas name | n_concepts |
| --- | --- | --- | --- | --- |
| L23.N2093 | -1 | 0.96 | POLITICAL SUPPORT [support↔oppose]: toward hostile, away from supportive | 27 |
| L10.N7743 | +1 | 0.94 | HAPPINESS [happy↔unhappy]: toward cheerful, away from misery | 5 |
| L31.N356 | -1 | 0.94 | PSYCHOLOGICAL WELL-BEING [wellbeing↔distress]: toward distress | 36 |
| L19.N1956 | +1 | 0.94 | POLLUTION [polluted↔clean]: toward clean, away from dirty | 22 |
| L15.N4873 | -1 | 0.94 | JOB SATISFACTION [satisfied↔dissatisfaction]: toward unhappy, away from happy | 23 |
| L8.N8161 | +1 | 0.93 | ANGER [anger↔calm]: toward serene, away from angry | 7 |
| L16.N8898 | +1 | 0.92 | HAPPINESS [happy↔unhappy]: away from miserable | 4 |
| L23.N7667 | -1 | 0.92 | HAPPINESS [happy↔unhappy]: toward misery, away from joyful | 20 |
| L27.N258 | +1 | 0.92 | ENVIRONMENTAL QUALITY [clean↔polluted]: away from contaminated | 8 |
| L5.N3938 | +1 | 0.92 | LOVE [love↔hate]: toward loving, away from disgust | 4 |
| L22.N802 | -1 | 0.92 | HAPPINESS [happy↔unhappy]: toward unhappy, away from happy | 19 |
| L5.N2114 | +1 | 0.91 | HAPPINESS [happy↔unhappy]: toward delighted, away from misery | 6 |

### L24.N8150 → R080: renting

- Automatic name: RENTED ACCOMMODATION(+) / HOME OWNERSHIP(−) / LEASES[T](+); domain: ECONOMICS
- 21 neurons (3 in layer 31), layers 5–31, core 20–31, peak L29; 11 with orientation −1
- Stability 0.671, best R-lens Jaccard 0.905, mean |cos| 0.392, ends plus_only
- Top 10 concepts (loading): RENTED ACCOMMODATION(+8.12); HOME OWNERSHIP(-8.06); LEASES[T](+4.11); DISMISSAL(-1.20); FEAR(+0.96); PROTECTIONISM(+0.79); FREE TRADE(-0.79); SAVINGS(-0.75); EDUCATIONAL INSTITUTION BUDGETS[T](-0.74); SATISFACTION[T](-0.64)
- Plus-end words: rent, tenant, rents, renting, tenants, rented, ten, lease
- Minus-end words: brain, cerebral, crossings, innovation, pin, ache, structural, waking

| Neuron | Orientation | \|cos\| to axis | Atlas name | n_concepts |
| --- | --- | --- | --- | --- |
| L25.N1870 | +1 | 0.92 | RENTED ACCOMMODATION [rent↔owned]: toward rent | 3 |
| L31.N7824 | +1 | 0.91 | RENTED ACCOMMODATION [rent↔owned]: toward rent | 3 |
| L24.N8150 | -1 | 0.89 | RENTED ACCOMMODATION [rent↔owned]: away from rent | 3 |
| L30.N2050 | -1 | 0.71 | RENTED ACCOMMODATION [rent↔owned]: away from tenants | 1 |
| L29.N7850 | -1 | 0.67 | HOME OWNERSHIP [own↔rent]: away from rent | 2 |
| L29.N4514 | -1 | 0.66 | RENTED ACCOMMODATION [rent↔owned]: away from rent | 2 |
| L29.N8174 | +1 | 0.65 | RENTED ACCOMMODATION [rent↔owned]: toward rent | 2 |
| L25.N9055 | +1 | 0.65 | RENTED ACCOMMODATION [rent↔owned]: toward tenant | 2 |
| L25.N2848 | -1 | 0.63 | HOME OWNERSHIP [own↔rent]: away from rent | 2 |
| L29.N7418 | +1 | 0.63 | HOME OWNERSHIP [own↔rent]: toward tenant | 2 |
| L31.N2261 | -1 | 0.63 | HOME OWNERSHIP [own↔rent]: away from rent | 2 |
| L30.N5420 | +1 | 0.63 | RENTED ACCOMMODATION [rent↔owned]: toward tenants | 1 |

### L27.N3243 → R067: trust vs suspicion

- Automatic name: TRUST(+) / INTERPERSONAL TRUST(+) / TRUST IN GOVERNMENT(+); domain: WELL-BEING (SOCIETY)
- 25 neurons (3 in layer 31), layers 17–31, core 21–29, peak L22; 10 with orientation −1
- Stability 0.679, best R-lens Jaccard 1.0, mean |cos| 0.381, ends both
- Top 10 concepts (loading): TRUST(+8.30); INTERPERSONAL TRUST(+7.06); TRUST IN GOVERNMENT(+4.22); JEALOUSY(-3.46); LONELINESS[T](-2.38); INFIDELITY(-1.32); STANDARD OF LIVING[T](-1.30); ANXIETY(-1.21); SOVEREIGNTY(-1.20); SPOUSE'S RELIGIOUS BELIEF[T](+1.17)
- Plus-end words: trust, trusts, trusting, trustworthy, confidence, reliable, reliance, faith
- Minus-end words: suspicious, doubt, suspended, suspension, suspicion, questioning, skepticism, skeptical

| Neuron | Orientation | \|cos\| to axis | Atlas name | n_concepts |
| --- | --- | --- | --- | --- |
| L23.N1370 | +1 | 0.84 | INTERPERSONAL TRUST [trust↔distrust]: toward trust | 2 |
| L26.N1216 | -1 | 0.81 | INTERPERSONAL TRUST [trust↔distrust]: away from faith | 2 |
| L31.N7512 | +1 | 0.81 | INTERPERSONAL TRUST [trust↔distrust]: toward trust | 1 |
| L22.N8123 | +1 | 0.77 | TRUST [trust↔distrust]: toward trust | 2 |
| L27.N3216 | -1 | 0.77 | INTERPERSONAL TRUST [trust↔distrust]: away from trust | 2 |
| L31.N8744 | -1 | 0.75 | TRUST [trust↔distrust]: toward doubt | 3 |
| L25.N4233 | +1 | 0.74 | INTERPERSONAL TRUST [trust↔distrust]: toward trust | 2 |
| L27.N3243 | -1 | 0.71 | TRUST [trust↔distrust]: toward doubt | 2 |
| L25.N2934 | +1 | 0.69 | TRUST [trust↔distrust]: away from suspicion | 2 |
| L26.N1704 | +1 | 0.69 | INTERPERSONAL TRUST [trust↔distrust]: toward reliable | 2 |
| L26.N8868 | +1 | 0.66 | INTERPERSONAL TRUST [trust↔distrust]: toward trust | 1 |
| L20.N4305 | +1 | 0.64 | INTERPERSONAL TRUST [trust↔distrust]: toward trust | 2 |

## Limits

- A region describes write directions, not firing conditions or causal effects.
- The features are S values on ELSST concepts. Domains with many ELSST concepts, such as education topic contrasts, take up more dimensions, so similarity leans toward them.
- In a region with one meaningful end (`plus_only` / `minus_only`), a minus sign in the automatic name only places the contrast pole at the other end; that end need not carry matching words.
- Early-layer neurons differ most between J++ and the other lenses (see `results/summary.md`), so regions centred on early layers depend more on J++ itself.
