# Pole word lists

The files `poles_part1.txt`, `poles_part2.txt` and `poles_part3.txt` hold the two-pole (B) word lists, one line per ELSST concept:

```
LABEL | pole A words | pole B words | source
```

`source` is `elsst_pair` when the opposite pole follows an opposite concept that ELSST already contains (for example EMPLOYMENT / UNEMPLOYMENT), and `written` otherwise.

## Rules for `written` lists

The `written` lists were drafted with a large language model (Claude, as the header of `poles_part1.txt` notes) under these rules:

- Pole A describes the concept as named, and pole B its opposite.
- Each pole has 4 to 8 single English words, in lower case.
- Head words shared by both poles (for example *government* in TRUST IN GOVERNMENT) are left out, because they cancel in A − B.

The lists were then proofread by hand.

## Additions

`poles_additions.txt` appends words to 38 lists that had fewer than 3 single-token words in a pole, because their original antonyms are multi-token in the Qwen3.5 tokenizer. The additions were written before any lens readout. HETEROSEXUALITY and HOMOSEXUALITY have no single-token third word for the heterosexual pole and stay unreadable.

## Freezing

`scripts/build_lexicon.py` turns these files and the ELSST CSV into `elsst_poles.json` and writes `build_report.txt`. `FROZEN.txt` records the sha256 of every input file, the built lexicon and the scoring scripts, taken before any concept was scored.
