# ELSST concepts × J++ lens: MLP write directions in Qwen3.5-4B

This project maps the concepts of the European Language Social Science Thesaurus (ELSST, release 7) onto the MLP neurons of Qwen3.5-4B. It reads each neuron's output direction through the J++ lens and scores it against word lists for every concept. It then names the neurons that pass fixed statistical rules. Only weights are used: there are no forward passes, and no GPU is needed.

A named neuron reads like this: `L22.N8123 · TRUST [trust↔distrust]: toward trust`. When the neuron is positively active, it raises the *trust* words in the model's final representation. A name can also say `away from`: `L24.N8150 · RENTED ACCOMMODATION [rent↔owned]: away from rent` lowers the *rent* words, which does not mean that it raises the *owned* words. A name describes what a neuron writes, not when it fires (see [Limits](#limits)).

The lexicon and the scoring and assignment scripts were frozen before any concept was scored. Their hashes are in `lexicon/FROZEN.txt`.

## Results

| Contrast | Readable concepts | Pass (BH, q ≤ 0.05) | With a non-literal neuron | (concept, neuron) pairs | Literal pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| B (two-pole) | 267 | 190 | 187 | 8,950 | 946 |
| T (topic) | 3,218 | 536 | 361 | 9,188 | 4,726 |

- 9,376 neurons in layers 0–30 are named, and 6,840 of them have at least one non-literal concept. In layer 31, read with the logit lens, 376 concepts pass and 654 neurons are named.
- Of the 9,376 neurons named in layers 0–30, 4,202 (45%) mainly raise the words of the pole they favour, 4,041 (43%) mainly lower the words of the opposite pole, and 1,133 (12%) do both (see [Names](#names-scriptsname_atlaspy)).
- Named neurons fall into two layer bands, layers 5–11 and layers 20–30.
- 77% of the J++ pairs also pass under the R lens, and 46% pass under the logit lens.
- The neurons form 224 numbered regions: 48 are stable, 79 moderate and 97 unstable. The largest three are R001, a good-versus-bad valence axis (423 neurons, peak layer 22); R002, education and school (245 neurons); and R003, female versus male (235 neurons).

`results/summary.md` and `results/regions/regions.md` give the full tables.

## Requirements

- Python 3 with `torch`, `numpy`, `safetensors` and `tokenizers`.
- A CPU only. The four scoring runs took about 90 minutes in total on a 16-thread CPU, and the other steps take minutes.

## Repository layout

```
assets/elsst/          ELSST release 7 concepts (CSV)
assets/jpp_release/    J++ lens release files (licence, checksums, reader); lens weights are downloaded
assets/qwen_tensors/   safetensors index; model tensors and tokenizer are downloaded
lexicon/               pole word lists, the built lexicon (elsst_poles.json) and FROZEN.txt
scripts/               lexicon builder, wiring check, scoring, assignment, names, regions, tests
results/               concept and neuron tables, summary, null records, regions
```

## Inputs

All inputs are pinned.

| Input | Source | Check |
| --- | --- | --- |
| Tied embedding / LM head, final RMSNorm weight, 32 `mlp.down_proj` matrices | `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, read by HTTP Range from the safetensors shards (`scripts/fetch_tensors.py`) | shard sizes, header dtype/shape/byte length, finite values |
| J++ lens (`jpp.pt`), R lens (`r.pt`), `excluded_token_ids.json` | `bubskee/qwen3.5-4b-r-jpp-lenses` @ `c1b9747f3861977df31482adc142eb3b38811546` (Apache-2.0) | release `SHA256SUMS` |
| ELSST release 7 English labels and hierarchy (`assets/elsst/ELSST_R7_concepts.csv`; 3,500 concepts, 3,451 not deprecated) | CESSDA ELSST, CC BY-SA 4.0 | sha256 `dd94ed2d1a6154f1ff1e7364e5f1b0c8a42480d3a0ce4b7a5f26f2f76195aeb2` |
| Tokenizer | Qwen3.5-4B `tokenizer.json` at the same revision, saved as `assets/qwen_tensors/tokenizer.json` | sha256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

## Method

### Lens readout and neuron ids

The lens maps a block-l output h (l = 0…30) to the block-31 output before the final norm: z = J_l h. The release computes this as `h @ J.T`. The readout is the final RMSNorm with weight (1 + w), followed by the tied head.

A neuron is one MLP channel. Neuron (l, i) is column i of `down_proj` in block l, written `L{l}.N{i}` with zero-based indices. Layers 0–30 give 31 × 9,216 = 285,696 lens neurons. Block 31 has no lens map, because its output is the lens target. Its 9,216 neurons are read with the logit lens and reported separately as `logit_L31`.

Three scripts check the pipeline:

- `scripts/check_wiring.py` checks that this pipeline and the release's own readout give the same top-10 tokens and per-token z-scores.
- `scripts/test_score.py` checks the bookkeeping on synthetic word lists.
- `scripts/make_synthetic_lexicon.py` builds a lexicon with planted neurons for an end-to-end test. For each planted neuron, pole A is its top tokens and pole B its bottom tokens.

### Score

For neuron (l, i), let d = `down_proj[l][:, i]` and y = (1 + w) ⊙ (J_l d). Let μ and Σ be the mean and covariance of the head's vocabulary rows, with `excluded_token_ids.json` removed. Then

S = (mean_{t∈A} W[t] − mean_{t∈B} W[t]) · y / √(yᵀ Σ y)

S is the mean vocabulary z-score of the pole-A tokens minus that of the pole-B tokens. S does not depend on the scale of y, so the RMS normalisation cancels. S > 0 means that the neuron, when positively active, favours pole A over pole B. It can do so by raising the A words, by lowering the B words, or both (see [Names](#names-scriptsname_atlaspy)). SwiGLU channels can be negative, so the sign is kept.

Each pole is split into two fixed halves, which gives two half scores, S₁ and S₂. The **replication score** is

R = min(|S₁|, |S₂|) if S₁ and S₂ have the same sign, else 0.

R is large only when both half scores agree. This excludes *literal* neurons, which write one pole word strongly and the rest weakly. Layers 22–30 contain such a neuron for almost any token, so the largest |S| over all neurons is usually a literal neuron, even for random word lists. In the synthetic test, a neuron whose own top-4 tokens formed pole A reached |S| = 5.1, below the null 95th percentile of the maximum |S| (5.9). Its two halves agreed (+5.2 and +5.1), so R detects it.

### Lexicon

`scripts/build_lexicon.py` builds `lexicon/elsst_poles.json`. Every concept has a **T** (topic) contrast. Concepts with a natural opposite also have a **B** (two-pole) contrast.

- **B, two-pole.**
  - The word lists are in `lexicon/poles_part1-3.txt`, one line per concept: `LABEL | pole A | pole B | source`.
  - There are 269 lists. For 15 of them (`source = elsst_pair`), the opposite is an ELSST concept, as in EMPLOYMENT / UNEMPLOYMENT. The other 254 (`written`) were drafted with a large language model under the rules in `lexicon/README.md` and then proofread by hand.
  - Head words shared by both poles, such as *government* in TRUST IN GOVERNMENT, cancel in A − B and are left out.
  - `lexicon/poles_additions.txt` adds single-token words to 38 lists whose original antonyms are multi-token.
- **T, topic.**
  - Pole A is the concept's own label words, from its preferred and alternative English labels.
  - Pole B is the label words of its ELSST siblings, the other narrower terms of the same broader concept.
  - When the siblings give fewer than 5 usable words, the contrast set widens one ancestor level at a time. At the top of the hierarchy it uses the other top-level concepts. Ancestors and the concept itself are always excluded.
  - A seeded sample caps the contrast set at 40 words.
- **Word rules.**
  - A word is kept only if `" " + word` is a single token outside the excluded set.
  - B words are used as written, in lower case.
  - T label words may fall back to `" Word"` and then `" WORD"`, because ELSST labels are upper case and include acronyms.
  - Label words shorter than 3 letters are dropped, as are stop-list words: function words and generic label filler such as *general, other, related, special, type, level, persons, people, based*.
  - A token that appears in both poles is removed from both.
- **Readability.**
  - B needs at least 3 kept words per pole.
  - T needs at least 1 own word and 5 contrast words. A T concept with exactly 1 own word has status `single_word`.
  - All other concepts are `unreadable`; they stay in the tables.
- **Split halves.** A shuffle seeded with sha256(`label|tag`) splits each pole into two halves. A single-word pole is used whole in both halves, and only the other pole is split (`half_note = A_whole`).

`lexicon/build_report.txt` gives the counts and the lexicon's sha256. Every run records the lexicon hash it scored in its `.json` sidecar.

### Nulls

Every run scores two nulls through the same pipeline:

- **Random-token null.** Words come from vocabulary tokens that decode to `" [a-z]{3,}"`, excluding excluded ids and all lexicon tokens. Each word replaces a real word from the same token-id decile, a rough frequency match.
- **Lexicon-word null.** Words are drawn from all words of the same family: all B pole words, or all T label words. This null tests whether real, frequent words have heavier tails than random tokens.

The null maximum depends strongly on pole size. Under the random-token null with J++, the 95th percentile of the maximum |S| is about 12 for a 3-word B pole and about 7 for 6 or more words. For T it is about 33 with one own word and about 9.5 with four or more. Nulls are therefore drawn per **size stratum**:

- B strata are the size of the smaller pole: 3, 4, 5, 6+.
- T strata are the number of own words: 1, 2, 3, 4, 5+.

Each stratum has 1,000 null rows per null. Each row copies the pole sizes and split halves of a random real concept from that stratum. The seeds are 20261206 (random-token) and 20261208 (lexicon-word).

### Assignment rules (`scripts/assign.py`)

Steps 1 and 2 decide which pairs are assigned. Steps 3–5 add labels and comparison columns and do not change the assignment.

1. **Concept test.**
   - M_c is the maximum R over the 285,696 lens neurons.
   - For each null, within the concept's stratum, p = (1 + #{null M ≥ M_c}) / (1 + 1,000). The concept's p is the larger of the two.
   - Benjamini–Hochberg is applied to all readable B and T contrasts together, at q = 0.05.
2. **Neuron assignment.** A neuron is assigned to a concept that passes step 1 when:
   - (a) R is at least the stratum's 95th percentile of the null M, using the larger of the two nulls; and
   - (b) both |S_half| are in that concept's top 1% over all 285,696 neurons.
3. **Lexical flag.** A pair is `lexical` when one pole word contributes more than half of S. Word t contributes z_t/|A| in pole A and −z_t/|B| in pole B. Lexical pairs are reported separately from semantic ones. Most T contrasts with one own word are lexical by construction.
4. **Layer 31** goes through the same steps in its own logit-lens run, with its own nulls and its own Benjamini–Hochberg.
5. **Comparisons.**
   - The same test on the maximum |S| is reported as `p_absS` and `q_absS`.
   - The R lens and the logit lens (layers 0–30) are scored and assigned by the same rules. The tables give the overlap of assigned pairs and the S of each J++ pair under the other lenses.

Each run keeps the top 2,000 neurons per concept by R. A concept whose 2,000th neuron still passes the threshold is flagged `truncated`. No concept in the J++ run is truncated.

### Names (`scripts/name_atlas.py`)

S is a difference between two poles, so a large |S| can come from one pole alone. The name of a neuron states which one. The favoured pole is A if S > 0 and B otherwise. The toward share is the part of |S| supplied by the mean z-score of the favoured pole; the opposite pole supplies the rest.

| Toward share | `direction` | Meaning |
| --- | --- | --- |
| ≥ 0.75 | `toward` | raises the favoured pole's words |
| 0.25–0.75 | `both` | raises one pole and lowers the other |
| ≤ 0.25 | `away` | lowers the opposite pole's words |

- **Format.** `LABEL [axis]: toward w, away from w`. The axis is `a↔b` for a B contrast and `vs neighbours` for a T contrast. A neuron assigned to several concepts is named after the one with the largest R relative to its threshold.
- **Words.** `writes_toward` and `writes_away_from` list up to four pole words that the neuron moves most in that direction, strongest first, each with |z| ≥ 3. The strongest word is always listed. A column is empty when the direction does not claim that end.
- **Scope.** Names do not affect scores, tests, assignments or regions.
- **External check.** `scripts/check_names_neuronpedia.py` compares the names of 200 random neurons with the J++ token lists that [Neuronpedia](https://www.neuronpedia.org/qwen3.5-4b) publishes for the same model, which hold the 20 strongest tokens at each end. Of 225 claimed ends, 155 (69%) have a matching token at that end, 70 match at neither end, and none matches only at the opposite end.

### Regions (`scripts/regions.py`)

Neurons that write the same concept axis are grouped into numbered regions. Neighbouring channel indices have no spatial meaning in a transformer, so a region is a functional group. Its layer span is reported with it.

- **Units.** A unit is a neuron with at least one non-literal pair: layers 0–30 under J++, and layer 31 under the logit lens. Layer 31 is the J++ target space, so its neurons are directly comparable. Neurons whose pairs are all literal are listed as word neurons and are not clustered.
- **Features.** Each unit is described by its S on every concept with at least one non-literal pair, computed from the weights as F = Ynᵀ M with M[:, c] = mean_A W − mean_B W.
- **Similarity.** The absolute cosine |cos|. A SwiGLU channel can be negative, so a neuron that writes an axis with the opposite sign belongs on the same axis. Each unit gets an orientation of ±1 within its region.
- **Clustering.** Average linkage on 1 − |cos|, computed with the nearest-neighbour chain algorithm. `scripts/test_regions.py` checks it against brute-force average linkage and on planted clusters with sign-flipped members.
- **Cut.** The cut is at τ, the 99th percentile of |cos| over 200,000 random pairs of lens neurons in the same feature space (seed 20261209). Clusters with at least 5 units are numbered R001, R002, … by size.
- **Stability.** The concept columns are resampled with replacement 100 times (seed 20261210), with τ recomputed and the units re-clustered each time. A region's stability is the mean, over resamples, of its best Jaccard with any resampled cluster. Grades: ≥ 0.75 stable, 0.6–0.75 moderate, < 0.6 unstable.
- **R-lens comparison.** The same rules are applied under the R lens. Its agreement with the J++ regions is ARI 0.72.
- **Naming.**
  - The region axis is the top right singular vector of the unit-normalised rows. Concept loadings are the mean oriented S.
  - `auto_name` lists the three largest loadings.
  - For each end of the axis, the table lists the 8 lexicon words it writes most strongly and, separately, the top vocabulary tokens.
  - `domain` is the most common ELSST top-level ancestor among the 10 largest loadings.
  - `sides` records whether each end contains the expected pole words of the top three concepts: `both`, `plus_only`, `minus_only` or `neither`.
  - `gist` is a short hand-written label for stable and moderate regions, based on `auto_name` and the end words. It is an interpretation, kept apart in `regions_gist.csv`.

## Outputs

`results/`:

- `concepts.csv`: one row per lexicon entry. It gives the status, pole words, max R, threshold, p under each null, q, BH decision, numbers of semantic and lexical neurons, peak layer, and the same decisions under the other lenses and for layer 31.
- `concept_neurons.csv`: one row per assigned (concept, neuron) pair. It gives S, sign, R, rank by R, split-half scores, the lexical flag with the dominant word and its share, and S and pass status under the R lens and the logit lens.
- `neuron_atlas.csv`: one row for each of the 294,912 neurons (layers 0–31). An assigned neuron carries its name, direction, the words it raises and lowers, and its number of concepts. Unassigned neurons have no name.
- `pole_share.csv`, `pole_share.json`: for each assigned pair, the mean z-score of each pole, the toward share, the direction and the words; and the counts by direction.
- `concept_layer_profile.csv`: assigned neurons and max |S| per layer for each concept.
- `summary.json`, `summary.md`: counts, thresholds, the null calibration check and lens agreement.
- `runs/`: the run script, the run settings of each scoring run (`*.json`) and its null rows (`*_nulls.json`). The raw score arrays (`*.npz`, about 95 MB each) are not stored; `score.py` regenerates them (see [Reproduce](#reproduce)).

`results/regions/`:

- `regions.csv`: one row per region.
- `region_neurons.csv`: one row per named neuron, with its region (or `none` / `word`), orientation and |cos| to the axis.
- `region_layers.csv`: unit counts per region and layer.
- `tree.npz`: the full merge tree in scipy linkage format.
- `regions_meta.json`: parameters, counts and input hashes.
- `regions_gist.csv`: the hand-written labels.
- `regions.md`: a summary with the stable and moderate regions and worked examples.

## Reproduce

The model tensors, the tokenizer and the two lens files are not stored in the repository. These commands download them into `assets/` at the pinned revisions and check the lens files:

```bash
python scripts/fetch_tensors.py assets/qwen_tensors
mkdir -p assets/jpp_release/lenses
curl -L -o assets/qwen_tensors/tokenizer.json https://huggingface.co/Qwen/Qwen3.5-4B/resolve/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/tokenizer.json
curl -L -o assets/jpp_release/lenses/jpp.pt https://huggingface.co/bubskee/qwen3.5-4b-r-jpp-lenses/resolve/c1b9747f3861977df31482adc142eb3b38811546/lenses/jpp.pt
curl -L -o assets/jpp_release/lenses/r.pt https://huggingface.co/bubskee/qwen3.5-4b-r-jpp-lenses/resolve/c1b9747f3861977df31482adc142eb3b38811546/lenses/r.pt
(cd assets/jpp_release && grep ' lenses/' SHA256SUMS | sha256sum -c -)
```

`fetch_tensors.py` reads `model.safetensors.index.json` from the directory it is given; that file is in the repository.

Then build the lexicon and run the pipeline:

```bash
python scripts/build_lexicon.py
python scripts/check_wiring.py jpp
python scripts/score.py --lens jpp   --out results/runs/jpp.npz
python scripts/score.py --lens r     --out results/runs/r.npz
python scripts/score.py --lens logit --out results/runs/logit.npz
python scripts/score.py --lens logit --layers 31 --out results/runs/logit31.npz
python scripts/assign.py --main results/runs/jpp.npz --compare results/runs/r.npz results/runs/logit.npz --l31 results/runs/logit31.npz
python scripts/name_atlas.py
python scripts/report.py --resultdir results
python scripts/test_regions.py
python scripts/regions.py --out results/regions
python scripts/regions_report.py --dir results/regions
```

`python scripts/check_names_neuronpedia.py` repeats the external check of the names. It needs network access.

## Limits

- The 4B J++ lens was fit on 64 WikiText prompts. Its readouts are hypotheses about write directions, not causal labels.
- Only single-token words can be read. A multi-word concept is read through its component words, which bring in their own meanings.
- A write direction is not a firing condition. A neuron that writes toward *trust* need not be active when the input is about trusting the government. Whether a neuron changes the model's answer is also untested; both questions need forward passes.
- A T contrast locates a concept relative to its ELSST neighbours, not relative to its opposite.
- Attention and Gated DeltaNet heads write to subspaces rather than single directions, and are not scored.

## License

- Code (`scripts/`, `results/runs/run_all.sh`): MIT, see `LICENSE`.
- Data (`assets/elsst/`, `lexicon/`, and `results/` except `run_all.sh`): CC BY-SA 4.0, see `LICENSE-DATA`. These files contain or are derived from ELSST.
- `assets/jpp_release/`: files from `bubskee/qwen3.5-4b-r-jpp-lenses`, Apache-2.0, with their own `LICENSE` and `NOTICE`.

ELSST attribution: Consortium of European Social Science Data Archives (CESSDA) and its national Service Providers. CESSDA and Service Providers (2026), *The European Language Social Science Thesaurus (ELSST)*, https://elsst.cessda.eu, https://doi.org/10.5281/zenodo.13843400. Licensed under CC BY-SA 4.0. Changes made here: the English labels and hierarchy were extracted to CSV, pole word lists were written for each concept, and neuron scores were computed against them.
