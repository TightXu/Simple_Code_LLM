# September 435M generation index

[Training comparisons](../POST_TRAINING.md) · [Machine-readable index](raw_index.json) · [Generator](../scripts/build_raw_index.py)

80 file paths contain 76 distinct files after normalizing line endings. The 166 contiguous segments cover 69 model labels and 14,990 physical rows. Counting identical segments once leaves 159 segments. Another 176 attempts overlap across protocols because both tuning runs include seed 0. There are 14,099 distinct recorded keys (model, column, task, seed). Repeated keys have identical records. Do not add overlapping runs as independent samples.

File links select one-based inclusive lines. Labels come from the records. The task names and exact generation seeds determine the table. A dash means the record has no lenient field. A repeat points to one equivalent segment, without claiming which copy came first.

## Repeated records

| Path | Lines | Same records in | Match |
| --- | ---: | --- | --- |
| [eval_sft_generations.jsonl](generations/eval_sft_generations.jsonl#L1-L220) | 1–220 | [generations_noise20_g9x5_sig.jsonl](generations/generations_noise20_g9x5_sig.jsonl#L1-L220) 1–220 | Whole file |
| [eval_sft_generations_6models.jsonl](generations/eval_sft_generations_6models.jsonl#L1-L55) | 1–55 | [eval_cross_generations.jsonl](generations/eval_cross_generations.jsonl#L111-L165) 111–165 | Segment only |
| [generations_g6_nl.jsonl](generations/generations_g6_nl.jsonl#L56-L110) | 56–110 | [generations_g3_nl.jsonl](generations/generations_g3_nl.jsonl#L56-L110) 56–110 | Whole file |
| [generations_g6_nl.jsonl](generations/generations_g6_nl.jsonl#L1-L55) | 1–55 | [generations_g3_nl.jsonl](generations/generations_g3_nl.jsonl#L1-L55) 1–55 | Whole file |
| [generations_g6_sig.jsonl](generations/generations_g6_sig.jsonl#L56-L110) | 56–110 | [generations_g3_sig.jsonl](generations/generations_g3_sig.jsonl#L56-L110) 56–110 | Whole file |
| [generations_g6_sig.jsonl](generations/generations_g6_sig.jsonl#L1-L55) | 1–55 | [generations_g3_sig.jsonl](generations/generations_g3_sig.jsonl#L1-L55) 1–55 | Whole file |
| [nl_eval_generations.jsonl](generations/nl_eval_generations.jsonl#L1-L220) | 1–220 | [generations_noise20_g9x5_nl.jsonl](generations/generations_noise20_g9x5_nl.jsonl#L1-L220) 1–220 | Whole file |

The two G6-named files match the G3 files. They supply no separate G6 result.

Generic SOUP-G9x5 copies match noise20 records. Their 220 rows per column belong in the 20-seed table.

## Tuning tasks · 5 seeds

11 functions × seeds 0, 42, 123, 999, 2024. 122 segments, 117 distinct.

| Model | Column | File | Lines | Attempts | Strict | Lenient | Repeat |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `A2-lr5e5-bestval` | Signature | [eval_sft_generations_6models.jsonl](generations/eval_sft_generations_6models.jsonl#L221-L275) | 221–275 | 55 | 22 | — | — |
| `A3-big-bestval` | Signature | [eval_sft_generations_6models.jsonl](generations/eval_sft_generations_6models.jsonl#L166-L220) | 166–220 | 55 | 28 | — | — |
| `A4-instr-bestval` | Signature | [eval_sft_generations_6models.jsonl](generations/eval_sft_generations_6models.jsonl#L276-L330) | 276–330 | 55 | 23 | — | — |
| `A4-instr-final` | Signature | [eval_sft_generations_a4final.jsonl](generations/eval_sft_generations_a4final.jsonl#L1-L55) | 1–55 | 55 | 33 | — | — |
| `A5-bigmix-bestval` | Instruction | [generations_a5_nl.jsonl](generations/generations_a5_nl.jsonl#L56-L110) | 56–110 | 55 | 6 | — | — |
| `A5-bigmix-bestval` | Signature | [generations_a5_sig.jsonl](generations/generations_a5_sig.jsonl#L56-L110) | 56–110 | 55 | 24 | — | — |
| `A5-bigmix-final` | Instruction | [generations_a5_nl.jsonl](generations/generations_a5_nl.jsonl#L1-L55) | 1–55 | 55 | 27 | — | — |
| `A5-bigmix-final` | Signature | [generations_a5_sig.jsonl](generations/generations_a5_sig.jsonl#L1-L55) | 1–55 | 55 | 33 | — | — |
| `A6-2ep-bestval` | Instruction | [generations_a6_nl.jsonl](generations/generations_a6_nl.jsonl#L56-L110) | 56–110 | 55 | 5 | — | — |
| `A6-2ep-bestval` | Signature | [generations_a6_sig.jsonl](generations/generations_a6_sig.jsonl#L56-L110) | 56–110 | 55 | 21 | — | — |
| `A6-2ep-final` | Instruction | [generations_a6_nl.jsonl](generations/generations_a6_nl.jsonl#L1-L55) | 1–55 | 55 | 25 | — | — |
| `A6-2ep-final` | Signature | [generations_a6_sig.jsonl](generations/generations_a6_sig.jsonl#L1-L55) | 1–55 | 55 | 27 | — | — |
| `A7-bigseed-bestval` | Instruction | [generations_a7_nl.jsonl](generations/generations_a7_nl.jsonl#L56-L110) | 56–110 | 55 | 34 | — | — |
| `A7-bigseed-bestval` | Signature | [generations_a7_sig.jsonl](generations/generations_a7_sig.jsonl#L56-L110) | 56–110 | 55 | 25 | — | — |
| `A7-bigseed-final` | Instruction | [generations_a7_nl.jsonl](generations/generations_a7_nl.jsonl#L1-L55) | 1–55 | 55 | 28 | — | — |
| `A7-bigseed-final` | Signature | [generations_a7_sig.jsonl](generations/generations_a7_sig.jsonl#L1-L55) | 1–55 | 55 | 36 | — | — |
| `A8-2to1-bestval` | Instruction | [generations_a8_nl.jsonl](generations/generations_a8_nl.jsonl#L56-L110) | 56–110 | 55 | 39 | — | — |
| `A8-2to1-bestval` | Signature | [generations_a8_sig.jsonl](generations/generations_a8_sig.jsonl#L56-L110) | 56–110 | 55 | 22 | — | — |
| `A8-2to1-final` | Instruction | [generations_a8_nl.jsonl](generations/generations_a8_nl.jsonl#L1-L55) | 1–55 | 55 | 31 | — | — |
| `A8-2to1-final` | Signature | [generations_a8_sig.jsonl](generations/generations_a8_sig.jsonl#L1-L55) | 1–55 | 55 | 27 | — | — |
| `A9-1to1-bestval` | Instruction | [generations_a9_nl.jsonl](generations/generations_a9_nl.jsonl#L56-L110) | 56–110 | 55 | 35 | — | — |
| `A9-1to1-bestval` | Signature | [generations_a9_sig.jsonl](generations/generations_a9_sig.jsonl#L56-L110) | 56–110 | 55 | 31 | — | — |
| `A9-1to1-final` | Instruction | [generations_a9_nl.jsonl](generations/generations_a9_nl.jsonl#L1-L55) | 1–55 | 55 | 24 | — | — |
| `A9-1to1-final` | Signature | [generations_a9_sig.jsonl](generations/generations_a9_sig.jsonl#L1-L55) | 1–55 | 55 | 19 | — | — |
| `BASE-best_val` | Signature | [eval_cross_generations.jsonl](generations/eval_cross_generations.jsonl#L56-L110) | 56–110 | 55 | 6 | — | — |
| `BASE-final` | Signature | [eval_cross_generations.jsonl](generations/eval_cross_generations.jsonl#L1-L55) | 1–55 | 55 | 5 | — | — |
| `BASE-merged` | Signature | [eval_cross_generations.jsonl](generations/eval_cross_generations.jsonl#L111-L165) | 111–165 | 55 | 4 | — | — |
| `BASE-merged` | Signature | [eval_sft_generations_6models.jsonl](generations/eval_sft_generations_6models.jsonl#L1-L55) | 1–55 | 55 | 4 | — | Segment |
| `G1-gold-bestval` | Instruction | [generations_g1_nl.jsonl](generations/generations_g1_nl.jsonl#L56-L110) | 56–110 | 55 | 43 | — | — |
| `G1-gold-bestval` | Signature | [generations_g1_sig.jsonl](generations/generations_g1_sig.jsonl#L56-L110) | 56–110 | 55 | 13 | — | — |
| `G1-gold-final` | Instruction | [generations_g1_nl.jsonl](generations/generations_g1_nl.jsonl#L1-L55) | 1–55 | 55 | 41 | — | — |
| `G1-gold-final` | Signature | [generations_g1_sig.jsonl](generations/generations_g1_sig.jsonl#L1-L55) | 1–55 | 55 | 11 | — | — |
| `G10-g8to1-bestval` | Instruction | [generations_g10_nl.jsonl](generations/generations_g10_nl.jsonl#L56-L110) | 56–110 | 55 | 46 | — | — |
| `G10-g8to1-bestval` | Signature | [generations_g10_sig.jsonl](generations/generations_g10_sig.jsonl#L56-L110) | 56–110 | 55 | 26 | — | — |
| `G10-g8to1-final` | Instruction | [generations_g10_nl.jsonl](generations/generations_g10_nl.jsonl#L1-L55) | 1–55 | 55 | 47 | — | — |
| `G10-g8to1-final` | Signature | [generations_g10_sig.jsonl](generations/generations_g10_sig.jsonl#L1-L55) | 1–55 | 55 | 31 | — | — |
| `G2-goldsig-bestval` | Instruction | [generations_g2_nl.jsonl](generations/generations_g2_nl.jsonl#L56-L110) | 56–110 | 55 | 32 | — | — |
| `G2-goldsig-bestval` | Signature | [generations_g2_sig.jsonl](generations/generations_g2_sig.jsonl#L56-L110) | 56–110 | 55 | 8 | — | — |
| `G2-goldsig-final` | Instruction | [generations_g2_nl.jsonl](generations/generations_g2_nl.jsonl#L1-L55) | 1–55 | 55 | 35 | — | — |
| `G2-goldsig-final` | Signature | [generations_g2_sig.jsonl](generations/generations_g2_sig.jsonl#L1-L55) | 1–55 | 55 | 22 | — | — |
| `G3-g11-bestval` | Instruction | [generations_g3_nl.jsonl](generations/generations_g3_nl.jsonl#L56-L110) | 56–110 | 55 | 40 | — | — |
| `G3-g11-bestval` | Instruction | [generations_g6_nl.jsonl](generations/generations_g6_nl.jsonl#L56-L110) | 56–110 | 55 | 40 | — | File |
| `G3-g11-bestval` | Signature | [generations_g3_sig.jsonl](generations/generations_g3_sig.jsonl#L56-L110) | 56–110 | 55 | 32 | — | — |
| `G3-g11-bestval` | Signature | [generations_g6_sig.jsonl](generations/generations_g6_sig.jsonl#L56-L110) | 56–110 | 55 | 32 | — | File |
| `G3-g11-final` | Instruction | [generations_g3_nl.jsonl](generations/generations_g3_nl.jsonl#L1-L55) | 1–55 | 55 | 32 | — | — |
| `G3-g11-final` | Instruction | [generations_g6_nl.jsonl](generations/generations_g6_nl.jsonl#L1-L55) | 1–55 | 55 | 32 | — | File |
| `G3-g11-final` | Signature | [generations_g3_sig.jsonl](generations/generations_g3_sig.jsonl#L1-L55) | 1–55 | 55 | 31 | — | — |
| `G3-g11-final` | Signature | [generations_g6_sig.jsonl](generations/generations_g6_sig.jsonl#L1-L55) | 1–55 | 55 | 31 | — | File |
| `G4-2stage-bestval` | Instruction | [generations_g4_nl.jsonl](generations/generations_g4_nl.jsonl#L56-L110) | 56–110 | 55 | 33 | — | — |
| `G4-2stage-bestval` | Signature | [generations_g4_sig.jsonl](generations/generations_g4_sig.jsonl#L56-L110) | 56–110 | 55 | 19 | — | — |
| `G4-2stage-final` | Instruction | [generations_g4_nl.jsonl](generations/generations_g4_nl.jsonl#L1-L55) | 1–55 | 55 | 32 | — | — |
| `G4-2stage-final` | Signature | [generations_g4_sig.jsonl](generations/generations_g4_sig.jsonl#L1-L55) | 1–55 | 55 | 18 | — | — |
| `G5-g15-bestval` | Instruction | [generations_g5_nl.jsonl](generations/generations_g5_nl.jsonl#L56-L110) | 56–110 | 55 | 31 | — | — |
| `G5-g15-bestval` | Signature | [generations_g5_sig.jsonl](generations/generations_g5_sig.jsonl#L56-L110) | 56–110 | 55 | 30 | — | — |
| `G5-g15-final` | Instruction | [generations_g5_nl.jsonl](generations/generations_g5_nl.jsonl#L1-L55) | 1–55 | 55 | 43 | — | — |
| `G5-g15-final` | Signature | [generations_g5_sig.jsonl](generations/generations_g5_sig.jsonl#L1-L55) | 1–55 | 55 | 36 | — | — |
| `G5-g15-s43-bestval` | Instruction | [generations_g5s43_nl.jsonl](generations/generations_g5s43_nl.jsonl#L56-L110) | 56–110 | 55 | 34 | — | — |
| `G5-g15-s43-bestval` | Signature | [generations_g5s43_sig.jsonl](generations/generations_g5s43_sig.jsonl#L56-L110) | 56–110 | 55 | 28 | — | — |
| `G5-g15-s43-final` | Instruction | [generations_g5s43_nl.jsonl](generations/generations_g5s43_nl.jsonl#L1-L55) | 1–55 | 55 | 41 | — | — |
| `G5-g15-s43-final` | Signature | [generations_g5s43_sig.jsonl](generations/generations_g5s43_sig.jsonl#L1-L55) | 1–55 | 55 | 36 | — | — |
| `G5-g15-s44-bestval` | Instruction | [generations_g5s44_nl.jsonl](generations/generations_g5s44_nl.jsonl#L56-L110) | 56–110 | 55 | 35 | — | — |
| `G5-g15-s44-bestval` | Signature | [generations_g5s44_sig.jsonl](generations/generations_g5s44_sig.jsonl#L56-L110) | 56–110 | 55 | 26 | — | — |
| `G5-g15-s44-final` | Instruction | [generations_g5s44_nl.jsonl](generations/generations_g5s44_nl.jsonl#L1-L55) | 1–55 | 55 | 42 | — | — |
| `G5-g15-s44-final` | Signature | [generations_g5s44_sig.jsonl](generations/generations_g5s44_sig.jsonl#L1-L55) | 1–55 | 55 | 37 | — | — |
| `G7-g2to1-bestval` | Instruction | [generations_g7_nl.jsonl](generations/generations_g7_nl.jsonl#L56-L110) | 56–110 | 55 | 43 | — | — |
| `G7-g2to1-bestval` | Signature | [generations_g7_sig.jsonl](generations/generations_g7_sig.jsonl#L56-L110) | 56–110 | 55 | 33 | — | — |
| `G7-g2to1-final` | Instruction | [generations_g7_nl.jsonl](generations/generations_g7_nl.jsonl#L1-L55) | 1–55 | 55 | 36 | — | — |
| `G7-g2to1-final` | Signature | [generations_g7_sig.jsonl](generations/generations_g7_sig.jsonl#L1-L55) | 1–55 | 55 | 38 | — | — |
| `G8-g3to1-bestval` | Instruction | [generations_g8_nl.jsonl](generations/generations_g8_nl.jsonl#L56-L110) | 56–110 | 55 | 47 | — | — |
| `G8-g3to1-bestval` | Signature | [generations_g8_sig.jsonl](generations/generations_g8_sig.jsonl#L56-L110) | 56–110 | 55 | 34 | — | — |
| `G8-g3to1-final` | Instruction | [generations_g8_nl.jsonl](generations/generations_g8_nl.jsonl#L1-L55) | 1–55 | 55 | 45 | — | — |
| `G8-g3to1-final` | Signature | [generations_g8_sig.jsonl](generations/generations_g8_sig.jsonl#L1-L55) | 1–55 | 55 | 30 | — | — |
| `G8-g3to1-s43-bestval` | Instruction | [generations_g8s43_nl.jsonl](generations/generations_g8s43_nl.jsonl#L56-L110) | 56–110 | 55 | 45 | — | — |
| `G8-g3to1-s43-bestval` | Signature | [generations_g8s43_sig.jsonl](generations/generations_g8s43_sig.jsonl#L56-L110) | 56–110 | 55 | 30 | — | — |
| `G8-g3to1-s43-final` | Instruction | [generations_g8s43_nl.jsonl](generations/generations_g8s43_nl.jsonl#L1-L55) | 1–55 | 55 | 42 | — | — |
| `G8-g3to1-s43-final` | Signature | [generations_g8s43_sig.jsonl](generations/generations_g8s43_sig.jsonl#L1-L55) | 1–55 | 55 | 29 | — | — |
| `G8-g3to1-s44-bestval` | Instruction | [generations_g8s44_nl.jsonl](generations/generations_g8s44_nl.jsonl#L56-L110) | 56–110 | 55 | 44 | — | — |
| `G8-g3to1-s44-bestval` | Signature | [generations_g8s44_sig.jsonl](generations/generations_g8s44_sig.jsonl#L56-L110) | 56–110 | 55 | 29 | — | — |
| `G8-g3to1-s44-final` | Instruction | [generations_g8s44_nl.jsonl](generations/generations_g8s44_nl.jsonl#L1-L55) | 1–55 | 55 | 45 | — | — |
| `G8-g3to1-s44-final` | Signature | [generations_g8s44_sig.jsonl](generations/generations_g8s44_sig.jsonl#L1-L55) | 1–55 | 55 | 30 | — | — |
| `G9-g5to1-bestval` | Instruction | [generations_g9_nl.jsonl](generations/generations_g9_nl.jsonl#L56-L110) | 56–110 | 55 | 50 | — | — |
| `G9-g5to1-bestval` | Signature | [generations_g9_sig.jsonl](generations/generations_g9_sig.jsonl#L56-L110) | 56–110 | 55 | 28 | — | — |
| `G9-g5to1-final` | Instruction | [generations_g9_nl.jsonl](generations/generations_g9_nl.jsonl#L1-L55) | 1–55 | 55 | 35 | — | — |
| `G9-g5to1-final` | Signature | [generations_g9_sig.jsonl](generations/generations_g9_sig.jsonl#L1-L55) | 1–55 | 55 | 28 | — | — |
| `G9-g5to1-s43-bestval` | Instruction | [generations_g9s43_nl.jsonl](generations/generations_g9s43_nl.jsonl#L56-L110) | 56–110 | 55 | 44 | — | — |
| `G9-g5to1-s43-bestval` | Signature | [generations_g9s43_sig.jsonl](generations/generations_g9s43_sig.jsonl#L56-L110) | 56–110 | 55 | 27 | — | — |
| `G9-g5to1-s43-final` | Instruction | [generations_g9s43_nl.jsonl](generations/generations_g9s43_nl.jsonl#L1-L55) | 1–55 | 55 | 38 | — | — |
| `G9-g5to1-s43-final` | Signature | [generations_g9s43_sig.jsonl](generations/generations_g9s43_sig.jsonl#L1-L55) | 1–55 | 55 | 29 | — | — |
| `G9-g5to1-s44-bestval` | Instruction | [generations_g9s44_nl.jsonl](generations/generations_g9s44_nl.jsonl#L56-L110) | 56–110 | 55 | 48 | — | — |
| `G9-g5to1-s44-bestval` | Signature | [generations_g9s44_sig.jsonl](generations/generations_g9s44_sig.jsonl#L56-L110) | 56–110 | 55 | 31 | — | — |
| `G9-g5to1-s44-final` | Instruction | [generations_g9s44_nl.jsonl](generations/generations_g9s44_nl.jsonl#L1-L55) | 1–55 | 55 | 34 | — | — |
| `G9-g5to1-s44-final` | Signature | [generations_g9s44_sig.jsonl](generations/generations_g9s44_sig.jsonl#L1-L55) | 1–55 | 55 | 28 | — | — |
| `SFT-bestval` | Signature | [eval_sft_generations_6models.jsonl](generations/eval_sft_generations_6models.jsonl#L111-L165) | 111–165 | 55 | 24 | — | — |
| `SFT-final` | Signature | [eval_sft_generations_6models.jsonl](generations/eval_sft_generations_6models.jsonl#L56-L110) | 56–110 | 55 | 23 | — | — |
| `SOUP-A7G8-020` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L1-L55) | 1–55 | 55 | 36 | — | — |
| `SOUP-A7G8-020` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L1-L55) | 1–55 | 55 | 36 | — | — |
| `SOUP-A7G8-035` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L56-L110) | 56–110 | 55 | 36 | — | — |
| `SOUP-A7G8-035` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L331-L385) | 331–385 | 55 | 31 | — | — |
| `SOUP-A7G8-050` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L111-L165) | 111–165 | 55 | 38 | — | — |
| `SOUP-A7G8-050` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L386-L440) | 386–440 | 55 | 29 | — | — |
| `SOUP-A7G8-065` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L166-L220) | 166–220 | 55 | 35 | — | — |
| `SOUP-A7G8-065` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L441-L495) | 441–495 | 55 | 33 | — | — |
| `SOUP-A7G8-080` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L221-L275) | 221–275 | 55 | 39 | — | — |
| `SOUP-A7G8-080` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L496-L550) | 496–550 | 55 | 35 | — | — |
| `SOUP-G10G5-050` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L606-L660) | 606–660 | 55 | 42 | — | — |
| `SOUP-G10G5-050` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L276-L330) | 276–330 | 55 | 33 | — | — |
| `SOUP-G5G8-050` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L276-L330) | 276–330 | 55 | 43 | — | — |
| `SOUP-G5G8-050` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L551-L605) | 551–605 | 55 | 36 | — | — |
| `SOUP-G8self-050` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L331-L385) | 331–385 | 55 | 44 | — | — |
| `SOUP-G8self-050` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L606-L660) | 606–660 | 55 | 32 | — | — |
| `SOUP-G8x3-bestval` | Instruction | [generations_g8x3_nl.jsonl](generations/generations_g8x3_nl.jsonl#L1-L55) | 1–55 | 55 | 47 | — | — |
| `SOUP-G8x3-bestval` | Signature | [generations_g8x3_sig.jsonl](generations/generations_g8x3_sig.jsonl#L1-L55) | 1–55 | 55 | 31 | — | — |
| `SOUP-G8x3-final` | Instruction | [generations_g8x3_nl.jsonl](generations/generations_g8x3_nl.jsonl#L56-L110) | 56–110 | 55 | 43 | — | — |
| `SOUP-G8x3-final` | Signature | [generations_g8x3_sig.jsonl](generations/generations_g8x3_sig.jsonl#L56-L110) | 56–110 | 55 | 31 | — | — |
| `SOUP-G9G5-030` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L386-L440) | 386–440 | 55 | 48 | — | — |
| `SOUP-G9G5-030` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L56-L110) | 56–110 | 55 | 32 | — | — |
| `SOUP-G9G5-050` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L441-L495) | 441–495 | 55 | 47 | — | — |
| `SOUP-G9G5-050` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L111-L165) | 111–165 | 55 | 31 | — | — |
| `SOUP-G9G5-070` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L496-L550) | 496–550 | 55 | 45 | — | — |
| `SOUP-G9G5-070` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L166-L220) | 166–220 | 55 | 35 | — | — |
| `SOUP-G9G8-050` | Instruction | [generations_soup_nl.jsonl](generations/generations_soup_nl.jsonl#L551-L605) | 551–605 | 55 | 47 | — | — |
| `SOUP-G9G8-050` | Signature | [generations_soup_sig.jsonl](generations/generations_soup_sig.jsonl#L221-L275) | 221–275 | 55 | 33 | — | — |

## Tuning tasks · 20 seeds

11 functions × seeds 0–19. 30 segments, 28 distinct.

| Model | Column | File | Lines | Attempts | Strict | Lenient | Repeat |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `G8-g3to1-bestval` | Instruction | [generations_noise20_g8bv_nl.jsonl](generations/generations_noise20_g8bv_nl.jsonl#L1-L220) | 1–220 | 220 | 175 | — | — |
| `G8-g3to1-bestval` | Signature | [generations_noise20_g8bv_sig.jsonl](generations/generations_noise20_g8bv_sig.jsonl#L1-L220) | 1–220 | 220 | 129 | — | — |
| `G8-g3to1-s43-bestval` | Instruction | [generations_noise20_g8s43_nl.jsonl](generations/generations_noise20_g8s43_nl.jsonl#L1-L220) | 1–220 | 220 | 169 | — | — |
| `G8-g3to1-s43-bestval` | Signature | [generations_noise20_g8s43_sig.jsonl](generations/generations_noise20_g8s43_sig.jsonl#L1-L220) | 1–220 | 220 | 119 | — | — |
| `G8-g3to1-s44-bestval` | Instruction | [generations_noise20_g8s44_nl.jsonl](generations/generations_noise20_g8s44_nl.jsonl#L1-L220) | 1–220 | 220 | 174 | — | — |
| `G8-g3to1-s44-bestval` | Signature | [generations_noise20_g8s44_sig.jsonl](generations/generations_noise20_g8s44_sig.jsonl#L1-L220) | 1–220 | 220 | 109 | — | — |
| `G9-g5to1-bestval` | Instruction | [generations_noise20_g9bv_nl.jsonl](generations/generations_noise20_g9bv_nl.jsonl#L1-L220) | 1–220 | 220 | 201 | — | — |
| `G9-g5to1-bestval` | Signature | [generations_noise20_g9bv_sig.jsonl](generations/generations_noise20_g9bv_sig.jsonl#L1-L220) | 1–220 | 220 | 120 | — | — |
| `G9-g5to1-s43-bestval` | Instruction | [generations_noise20_g9s43_nl.jsonl](generations/generations_noise20_g9s43_nl.jsonl#L1-L220) | 1–220 | 220 | 178 | — | — |
| `G9-g5to1-s43-bestval` | Signature | [generations_noise20_g9s43_sig.jsonl](generations/generations_noise20_g9s43_sig.jsonl#L1-L220) | 1–220 | 220 | 110 | — | — |
| `G9-g5to1-s44-bestval` | Instruction | [generations_noise20_g9s44_nl.jsonl](generations/generations_noise20_g9s44_nl.jsonl#L1-L220) | 1–220 | 220 | 193 | — | — |
| `G9-g5to1-s44-bestval` | Signature | [generations_noise20_g9s44_sig.jsonl](generations/generations_noise20_g9s44_sig.jsonl#L1-L220) | 1–220 | 220 | 131 | — | — |
| `G9-g5to1-s45-bestval` | Instruction | [generations_noise20_g9s45_nl.jsonl](generations/generations_noise20_g9s45_nl.jsonl#L1-L220) | 1–220 | 220 | 197 | — | — |
| `G9-g5to1-s45-bestval` | Signature | [generations_noise20_g9s45_sig.jsonl](generations/generations_noise20_g9s45_sig.jsonl#L1-L220) | 1–220 | 220 | 162 | — | — |
| `G9-g5to1-s46-bestval` | Instruction | [generations_noise20_g9s46_nl.jsonl](generations/generations_noise20_g9s46_nl.jsonl#L1-L220) | 1–220 | 220 | 199 | — | — |
| `G9-g5to1-s46-bestval` | Signature | [generations_noise20_g9s46_sig.jsonl](generations/generations_noise20_g9s46_sig.jsonl#L1-L220) | 1–220 | 220 | 130 | — | — |
| `SOUP-G5x3-final` | Instruction | [generations_noise20_g5x3fi_nl.jsonl](generations/generations_noise20_g5x3fi_nl.jsonl#L1-L220) | 1–220 | 220 | 163 | — | — |
| `SOUP-G5x3-final` | Signature | [generations_noise20_g5x3fi_sig.jsonl](generations/generations_noise20_g5x3fi_sig.jsonl#L1-L220) | 1–220 | 220 | 139 | — | — |
| `SOUP-G8x3-bestval` | Instruction | [generations_noise20_soup3_nl.jsonl](generations/generations_noise20_soup3_nl.jsonl#L1-L220) | 1–220 | 220 | 196 | — | — |
| `SOUP-G8x3-bestval` | Signature | [generations_noise20_soup3_sig.jsonl](generations/generations_noise20_soup3_sig.jsonl#L1-L220) | 1–220 | 220 | 123 | — | — |
| `SOUP-G9G5-030` | Instruction | [generations_noise20_g9g5_030_nl.jsonl](generations/generations_noise20_g9g5_030_nl.jsonl#L1-L220) | 1–220 | 220 | 188 | — | — |
| `SOUP-G9G5-030` | Signature | [generations_noise20_g9g5_030_sig.jsonl](generations/generations_noise20_g9g5_030_sig.jsonl#L1-L220) | 1–220 | 220 | 129 | — | — |
| `SOUP-G9top2-bestval` | Instruction | [generations_noise20_g9top2_nl.jsonl](generations/generations_noise20_g9top2_nl.jsonl#L1-L220) | 1–220 | 220 | 191 | — | — |
| `SOUP-G9top2-bestval` | Signature | [generations_noise20_g9top2_sig.jsonl](generations/generations_noise20_g9top2_sig.jsonl#L1-L220) | 1–220 | 220 | 130 | — | — |
| `SOUP-G9x3-bestval` | Instruction | [generations_noise20_g9x3bv_nl.jsonl](generations/generations_noise20_g9x3bv_nl.jsonl#L1-L220) | 1–220 | 220 | 195 | — | — |
| `SOUP-G9x3-bestval` | Signature | [generations_noise20_g9x3bv_sig.jsonl](generations/generations_noise20_g9x3bv_sig.jsonl#L1-L220) | 1–220 | 220 | 121 | — | — |
| `SOUP-G9x5-bestval` | Instruction | [generations_noise20_g9x5_nl.jsonl](generations/generations_noise20_g9x5_nl.jsonl#L1-L220) | 1–220 | 220 | 186 | — | — |
| `SOUP-G9x5-bestval` | Instruction | [nl_eval_generations.jsonl](generations/nl_eval_generations.jsonl#L1-L220) | 1–220 | 220 | 186 | — | File |
| `SOUP-G9x5-bestval` | Signature | [eval_sft_generations.jsonl](generations/eval_sft_generations.jsonl#L1-L220) | 1–220 | 220 | 129 | — | File |
| `SOUP-G9x5-bestval` | Signature | [generations_noise20_g9x5_sig.jsonl](generations/generations_noise20_g9x5_sig.jsonl#L1-L220) | 1–220 | 220 | 129 | — | — |

## Release selection · 10 seeds

12 functions × seeds 0–9. 14 segments, 14 distinct.

| Model | Column | File | Lines | Attempts | Strict | Lenient | Repeat |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `G8-g3to1-bestval` | Instruction | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L1561-L1680) | 1561–1680 | 120 | 91 | 91 | — |
| `G8-g3to1-bestval` | Signature | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L1441-L1560) | 1441–1560 | 120 | 58 | 68 | — |
| `G9-g5to1-bestval` | Instruction | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L841-L960) | 841–960 | 120 | 97 | 101 | — |
| `G9-g5to1-bestval` | Signature | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L721-L840) | 721–840 | 120 | 56 | 66 | — |
| `G9-g5to1-s44-bestval` | Instruction | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L601-L720) | 601–720 | 120 | 91 | 91 | — |
| `G9-g5to1-s44-bestval` | Signature | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L481-L600) | 481–600 | 120 | 52 | 63 | — |
| `G9-g5to1-s45-bestval` | Instruction | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L121-L240) | 121–240 | 120 | 80 | 80 | — |
| `G9-g5to1-s45-bestval` | Signature | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L1-L120) | 1–120 | 120 | 54 | 64 | — |
| `G9-g5to1-s46-bestval` | Instruction | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L361-L480) | 361–480 | 120 | 101 | 101 | — |
| `G9-g5to1-s46-bestval` | Signature | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L241-L360) | 241–360 | 120 | 54 | 66 | — |
| `SOUP-G8x3-bestval` | Instruction | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L1321-L1440) | 1321–1440 | 120 | 91 | 91 | — |
| `SOUP-G8x3-bestval` | Signature | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L1201-L1320) | 1201–1320 | 120 | 60 | 70 | — |
| `SOUP-G9top2-bestval` | Instruction | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L1081-L1200) | 1081–1200 | 120 | 93 | 93 | — |
| `SOUP-G9top2-bestval` | Signature | [heldout_generations.jsonl](generations/heldout_generations.jsonl#L961-L1080) | 961–1080 | 120 | 55 | 66 | — |

## Related tables

- Tuning summaries for [signatures](tables/eval_sft_summary.json) and [instructions](tables/nl_eval_summary.json).
- [Lenient rejudging](tables/lenient_results.json) checks failed attempts again and accepts in-place sorting. The table uses a 55-point scale per column. The precision runs have 220 attempts per column.
- [Release selection](tables/heldout_results.json) records both criteria. Its [summary](tables/heldout_summary.json) rescales scores to 110.
- [Weight averages](tables/soup_summary.md) and [individual run summaries](tables/).
