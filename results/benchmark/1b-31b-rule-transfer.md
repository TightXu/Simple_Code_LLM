# Does a Python prompt make the problem easier?

On December 17, 2026, I asked why our 1B model passed 31 HumanEval problems yet struggled with new instructions under a shared function signature. Twenty-nine of those 31 successes were on problems with `>>>` in the prompt. I wanted to separate three explanations. Did the model use the examples, did it recognize that particular marker, or were those tasks easier for this model to begin with?

An AI assistant implemented the controls, audited the results, and ran the training comparisons locally. The experiments started from the previously selected CN checkpoint at step 80. They kept the same 1,095,845,888 parameters, tokenizer and 30,977,679,360-token pretraining run. The original weights and data stayed intact.

## Start with the same problem

We reproduced all 164 previously recorded outputs and execution results using seed 0. The official score stays at 31/164. For a separate diagnostic we used seeds 0, 42 and 123, keeping the same question, grading code and decoding settings within a comparison. The 76 marked questions thus have 228 attempts each time we change a presentation.

| Presentation on the 76 marked questions | Passed /228 | Newly passed | Newly failed |
| --- | ---: | ---: | ---: |
| Original | 78 | — | — |
| Replace every `>>>` with `...` | 78 | 4 | 4 |
| Replace every `>>>` with `---` | 78 | 4 | 4 |
| Remove the marker and following space | 76 | 5 | 7 |
| Remove the displayed example block | 82 | 14 | 10 |

Both substitutions changed exactly one token per marker and left subsequent token positions unchanged. Replacing the signs with dots changed 108 completions, but only eight verdicts. Its net change was zero percentage points, with a paired 95% interval of −2.63 to +2.19 points. On another 65 questions with a recognizable call but no marker, adding the marker left the total at 5/195, with one gain and one loss.

For 135 questions we could extract one literal call and answer from the public prompt itself. We presented the same example in different ways. Without the display block, CN passed 88/405. With an unmarked call and output on separate lines it passed 86, with `...` it passed 85, and with `>>>` it passed 84. A call alone with the prompt marker produced 80 passes. The gain from giving the full marked example over no displayed example was −0.99 percentage points, with an interval of −4.20 to +2.22.

Every official implementation still passed the original tests under all 1,517 prompt variants checked. On one task, the first literal example in the original prompt disagreed with the reference implementation. Excluding it left all the numerators above unchanged. The removal experiments kept incidental examples inside explanatory prose, and four prompts without a distinct display block were left intact.

## What the marker predicted

| Original group | Marked | Unmarked |
| --- | ---: | ---: |
| Problems | 76 | 88 |
| Type annotations | 57 | 3 |
| Among the first 66 problems | 63 | 3 |
| Median reference length in tokens | 40.5 | 57 |
| Original passes, three seeds | 78/228 | 8/264 |
| Without the example block | 82/228 | 6/264 |
| Without the target function's description or examples | 47/228 | 0/264 |

The gap between the groups survived removing the examples. Short answers mattered. Of 86 original passes across the three seeds, 85 involved a reference shorter than 64 tokens. Matching the two groups coarsely by reference length still left a large difference. The task mix, number of constraints, strength of the tests and prior familiarity may all contribute.

We also replaced the entry name under two conditions. Across the 75 marked problems whose tests allowed a rename, the original name gave 47/225 passes with just the interface, imports and any earlier helpers. Two neutral alternatives gave 5 and 10. Restoring the written requirement, still without displayed examples, gave 82, 83 and 76 respectively. One public test directly calls the original function by name and failed the reference control after renaming. That task was excluded only where renaming was required.

The interface sometimes hinted at a familiar algorithm. These tests cannot distinguish an informative name from prior exposure to similar code. A normalized exact-text check of the direct SFT lineage and recorded CN samples found no full public prompts or full docstrings. Pretraining overlap remains unresolved. HumanEval supplied no training questions, training rewrites, answers or selection scores for the new students.

## A smaller task made the failure visible

We wrote 64 computations over lists of numbers, words, integer pairs or labeled amounts. For each we asked for every computed value, then asked for just the values meeting a threshold. The signature and inputs stayed fixed. Each request was sampled three times. In one case CN correctly mapped each integer to its remainder modulo five. Asked to keep remainders of at least two, it wrote

```python
return [x % 5 for x in rows if x >= 2]
```

For an input of 6, that returns 1 when the list should be empty. Across 163 failed filtering attempts, 90 matched an alternative program that computed the requested values but compared a raw input, one of its fields or a word length with the threshold. We counted only unique matches across the alternative behaviors tested. Nine failed attempts behaved exactly like the unfiltered operation.

| Prompt | All 64 computations /192 | No prior behavior match on either version /54 |
| --- | ---: | ---: |
| Return every computed value | 144 | 30 |
| Also stress returning one result per input | 149 | 31 |
| Stress including even the values below a threshold | 41 | 11 |
| Keep only values meeting the threshold | 29 | 0 |

The last three prompts were matched in token length per problem. The second and third rows require the same output. Mentioning a threshold that did not require filtering changed the answer substantially. The length check and error classification were added after the initial observations. A behavior match is a screening signal and cannot establish whether a particular checkpoint was trained on the task.

## Could the model recognize a program it could not write?

We held 60 original families apart for diagnosis. Each has four specifications made by varying two independent rules. In one task, take the absolute values of a sequence, split it into consecutive pairs, and either keep or discard a short final group. Independently, return each group's sum or maximum. The same input can now have four different correct outputs.

One diagnostic measured the mean log probability per token of each of the four reference implementations, including the end token. A second asked the model to complete the function without seeing the references. All generated programs were graded by execution. Displayed examples had different inputs from the scoring cases.

| Prompt given to the fixed CN | Correct reference ranked first /240 | Generated program passed /720 |
| --- | ---: | ---: |
| Full description | 143 | 32 |
| Short description | 147 | 50 |
| Full description and two `>>>` examples | 150 | 24 |
| Same two examples without a marker | 149 | 18 |
| Same two examples with `...` | 150 | 18 |
| Full description and algorithm outline | 152 | 57 |
| Supplied first line of the implementation | 143 | 94 |

The supplied line computed the intermediate values. Its result measures assisted completion. It recovered 74 previously failed cases and lost 12. A separate execution check on the two displayed inputs exposed a circular-neighbor error missed by the original tests. We added 76–97 new inputs per diagnostic family before training and rechecked every positive in the ten main conditions. This reduced the assisted count to 93. The other nine counts stayed unchanged.

Of the 720 completions after two marked examples, only 32 satisfied both examples and 24 passed the independent tests. Exchanging the displayed outputs between neighboring rules, without changing the inputs, rarely produced a program implementing the wrong rule exactly. These low absolute scores limit the sensitivity of that test.

## Teach two combinations or three

For the training experiments, the assistant generated 8,192 candidate four-way tasks and checked agreement between separately written solutions and an oracle. The training set contained 1,164 four-way tasks from 582 families. For two values of the numeric parameter in each family we kept the same combination hidden. The two-combination control repeated two diagonal cells, so the switches always varied together in that family. The three-combination version replaced one of those repeated exposures with a third cell. Both kept the same fourth cell hidden.

Both students received 7,008 supervised requests in 146 updates, including four extra practice-only tasks per pass for batch alignment. Each step used 48 requests and 16 old training contexts for matching the original model's output distribution. The two conditions had 420,264 and 420,208 supervised answer tokens. We used 32,768 physical token positions per update including padding, isolated requests, masked prompt tokens, supervised end tokens and a peak learning rate of 0.000002. Subsequent variations were recorded before their runs. Each run saved one full-precision endpoint.

With familiar phrasing, both students passed the same 205 of 240 development questions constructed from new combinations of measurement and operation. With the held-back wording, they passed 32 and 31. The third training cell gave little additional benefit here. Rules recur across many families, so two examples in one family can be complemented by examples in another.

## Did training with examples change the answer?

Three more students received examples on half the presentations. Their 7,008 target bodies, old contexts, order and update settings were identical to the three-combination student. For the two marker conditions, exactly two token positions per displayed pair changed. The rows below vary training, and the columns vary prompting at evaluation. Each cell is the number passed on the same 240 development questions, with the held-back wording.

| During training | No examples | Unmarked | `...` | `>>>` |
| --- | ---: | ---: | ---: | ---: |
| No examples | 31 | 19 | 27 | 24 |
| Unmarked | 26 | 37 | 32 | 29 |
| `...` | 25 | 35 | 33 | 29 |
| `>>>` | 25 | 37 | 34 | 32 |

Training with examples changed how students responded to examples from this grammar. The student trained with three greater-than signs passed two fewer tasks with that marker than with dots. The student trained with dots passed four fewer with the greater-than signs than with dots. That interaction was +0.83 percentage points, with a 95% interval of −2.08 to +3.75. On 196 separately authored requirements, the same marker interaction was −0.51 points, with an interval of −2.04 to +1.02. We found no reliable special advantage for `>>>`.

## When wider wording made old tasks worse

The next question was why changing the wording cost so many passes. Among 208 failed programs on the two-combination student's rephrased questions, replacing only the code after the first assignment with the reference tail repaired 100. Replacing only the assignment repaired 17. Neither single replacement worked in 67 cases, and 24 implementations had a different structure. These are diagnostic repairs only.

A local model rewrote the 3,492 distinct requests the three-combination student had been taught. A second model saw only a new description and the signature. Its implementation reproduced the required behavior on 2,969 rewrites. We used those descriptions on 2,980 presentations, accounting for repeated practice items. All 7,008 supervised answers stayed identical. Another student trained on varied clause order, terms and function names.

The independent rewrites helped with unfamiliar descriptions of the same operations, but the student began applying one familiar opening to unrelated problems. On the earlier 792 development attempts neither CN nor the three-combination student had started any response with `scores =`. The independently rewritten student did so 360 times. The clause variation did so 658 times. Only 22 and 35 of those responses passed.

We changed the contexts used for retention. Q had trained on pairs of different requirements under a single signature. We retrieved 876 pairs from its actual training data, checked the original positive target positions and reproduced 1,752 program fingerprints. Each update now used 12 of these earlier contexts plus four of CN's previous requests. We matched the frozen CN distribution there with KL divergence. None came from a development or test split.

We also tried a different implementation on half the presentations. One group used direct restatements. Another stressed inclusion, rejection and which quantity to compare. Both used a lower peak learning rate and stronger retention. The repeated opening disappeared on older development tasks, but paired performance did not recover fully. A final student retained the independent rewrites and original code, switched retention contexts and gave extra weight to the first eight answer positions on those contexts. Repeated openings on the earlier tasks fell from 360 to 57. The changes were combined, so their separate effects remain uncertain.

## Development record

For a separate set of ordinary requests, one local teacher wrote two tasks under a shared signature and another solved each independently. Of 4,096 proposals, 1,035 passed initial checks and 492 had matching implementations. After screening for overlap, checking two distinguishing examples and removing duplicates, 199 pairs remained. We split them evenly within input type, using 98 for development and 98 for confirmation. Three were left unused.

| Model | Change | New combinations /240 | All four /60 | Natural /196 | Natural pairs /98 | Earlier single /792 | Earlier pairs /396 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CN | Starting point | 1 | 0 | 22 | 5 | 289 | 111 |
| diagonal | Two combinations | 32 | 2 | 30 | 7 | 258 | 80 |
| triangle | Three combinations | 31 | 0 | 26 | 6 | 260 | 80 |
| repl | Marked examples | 25 | 1 | 26 | 7 | 251 | 74 |
| dots | Equal-length marker control | 25 | 1 | 28 | 8 | 248 | 79 |
| plain | Unmarked examples | 26 | 1 | 29 | 8 | 248 | 73 |
| preserve | Three combinations with paired retention | 29 | 0 | 30 | 8 | 266 | 86 |
| voice | Independently verified rewrites | 47 | 6 | 18 | 5 | 134 | 25 |
| clauses | Different terms and clause order | 46 | 4 | 10 | 3 | 83 | 19 |
| varied | Alternate implementation and direct wording | 18 | 0 | 24 | 2 | 245 | 68 |
| roles | Same code with contrasting requirements | 6 | 0 | 22 | 3 | 247 | 70 |
| anchored | Rewrites with stronger early retention | 44 | 6 | 23 | 7 | 249 | 85 |

No examples are supplied in this table. New combinations use the reserved phrasing. These and the separately authored tasks use greedy decoding in batches of 64. The earlier development bank keeps its historical two indentation settings and three seeds. All use at most 256 generated tokens. No student was selected by training loss.

The rules were fixed before training. The general score gives 30% each to separately authored individual and paired accuracy, and 20% each to earlier individual and paired accuracy. The composition scores give equal weight to the missing combination at a familiar number, that combination at a new number, individual cases on unseen combinations of measurement and operation, and all four correct on those unseen combinations. They are computed separately with and without examples.

The general rule selected `preserve`. It led CN by 0.30 percentage points, with a paired interval of −4.15 to +4.57. The two composition rules selected `voice` without examples and `clauses` with examples. The model list and weights were then frozen. No further training used any of the checks below.

## Official public evaluation after selection

| Model | Signature /55 | HumanEval /164 | Sum /219 | English instructions /55 | Four extra spaces /164 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CN, prior result | 35 | 31 | 66 | 41 | 34 |
| preserve | 36 | 31 | 67 | 42 | 31 |
| voice | 34 | 29 | 63 | 41 | 32 |

Only the two new leaders for general and unassisted composition received this public evaluation. The project tasks use 11 functions with five seeds. The public score uses one attempt per problem at the original input boundary. For `preserve`, four HumanEval questions changed from failing to passing and four changed in the opposite direction. Its one additional point in the combined total came from the project tasks. For `voice`, three public problems improved and five regressed.

## Confirmation on new combinations

We reserved two kinds of structural checks. In 174 exercise families the hidden cell was tested at an exposed number and at another number that had never been used for that family. The remaining 60 families used previously unpaired measurements and operations. The table uses the third wording, which was kept out of training. All models receive the same tasks and no examples.

| Model | Hidden cell /174 | New number /174 | New combinations /240 | All four /60 | Natural /196 | Natural pairs /98 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CN | 3 | 6 | 1 | 0 | 23 | 6 |
| diagonal | 37 | 36 | 40 | 3 | 24 | 5 |
| triangle | 37 | 34 | 42 | 3 | 24 | 6 |
| preserve | 37 | 35 | 37 | 3 | 23 | 4 |
| voice | 48 | 39 | 50 | 8 | 19 | 4 |
| clauses | 38 | 38 | 52 | 7 | 13 | 4 |

On the same 240 questions under the familiar training style, CN, the two-combination student and the three-combination student passed 10, 213 and 215 respectively. The comparison with 1, 40 and 42 under changed wording shows how much the surface form still mattered. The two-combination and three-combination students each completed all four cases in only three families under the new wording.

On the separately authored 98 confirmation pairs, `preserve` matched CN's individual count and solved both requirements of two fewer pairs. The strongest development model for unassisted composition, `voice`, improved the four-part composition score by 19.6 percentage points on confirmation. Its 95% paired interval was +14.6 to +24.9 points. The same student passed four fewer individually authored natural requests than CN. The improvement is clear within the family of synthetic operations. Transfer to less structured tasks remains a separate question.

## Revisiting the error and testing fresh computations

The original 64 computations informed our diagnosis, so we report their post-selection scores separately. Here every column has 192 executions. The last column counts a specific family of wrong comparisons among the failures in the second column.

| Model | Return every value | Keep values above or at the threshold | Include even those below the threshold | Compared another quantity |
| --- | ---: | ---: | ---: | ---: |
| CN | 144 | 29 | 41 | 90 |
| diagonal | 185 | 47 | 164 | 36 |
| triangle | 185 | 48 | 161 | 36 |
| preserve | 180 | 50 | 166 | 36 |
| voice | 189 | 187 | 0 | 0 |
| clauses | 151 | 174 | 21 | 1 |
| anchored | 172 | 79 | 143 | 23 |

The `voice` student solved 187 filtering requests yet failed all 192 reminders that the low values should also be returned. On the remainder exercise, it correctly compared the computed remainder with two. Given the reminder, it instead returned the slice starting at index two.

To check how much of this transferred, we added a post-selection probe with newly authored computations. The first novelty check left only nine word computations, short of the predeclared minimum of ten per input type. Before generating any answers on this probe, we extended the input pool and ran the same screen in the original order. There were 122 candidate computations in total. The first 16 eligible ones of each type gave 64 matched families. Each exercise has an independently coded oracle, a solution and tests distinguishing the two output requirements. No result changed the model roster.

In the new probe, scores fell sharply under a different interface. This also changed the decoder and task population. To separate the effects, we ran all frozen models on both sets of computations with the same greedy decoder, varying function name, argument name and description independently. The following table shows just the filtering condition for `voice` on the new computations. Both descriptions use exactly the same operation and threshold.

| Signature | First wording /64 | Second wording /64 |
| --- | ---: | ---: |
| `make_scores(rows)` | 39 | 29 |
| `make_scores(items)` | 37 | 6 |
| `transform_batch(rows)` | 38 | 26 |
| `transform_batch(items)` | 38 | 4 |

For the first new computation the task was to add 14 to every number and keep only computed values of at least 20. The first description elicited a list of transformed values and a comparison against that list. The second yielded `[x + 14 for x in items if x >= 20]`. The original failure reappeared even under an unchanged function signature.

The original three sampling seeds gave a similar warning in a follow-up on CN and `anchored`. With the new computations, `anchored` and the signature `transform_batch(rows)`, the first formulation passed 77/192 and the second passed 0/192. Averaging over the four signatures, the change of wording cost 23.7 percentage points, with a family-level interval of −32.2 to −15.8. The name, the argument token and the way the request was stated interacted. No wording was chosen to recalculate official scores.

## A separate blind test on independently written families

The development and composition results still left a harder question. Could a model handle a program with a new purpose, vocabulary and output structure? The study reserved a separate 20-family test with five families each for integer lists, word lists, pairs of integers, and labeled integer amounts. We fixed the model roster before sealing the exam. The authors, independent solver and exclusion checks ran locally.

Producing all four types without behavioral overlap required 4,320 candidate families. The original integer allowance of 2,376 yielded only four qualifying families. We extended the numbering in the same order without relaxing the tests or substituting a development question. The final inventory had 2,736 integer candidates, 792 labeled-amount candidates, 648 word candidates and 144 integer-pair candidates. We kept the first five qualifying families of each type. Earlier timing trials changed the CPU writer's concurrency from four requests to eight. The same final prompts, scoring programs, signatures and seeds were used for all six models.

Each family has two requirements under one signature at each of three numeric settings. With two indentation boundaries and three seeds, that gives 36 generated programs or 18 pairs per family. A paired pass requires both programs to pass under the same number, indentation and seed. The final column is a separate reference-present diagnostic, with no sampling. We ranked the two supplied reference programs independently against each requirement, counting a match only if both were ranked correctly.

| Model | Individual /720 | Both /360 | Families with a pair /20 | Both references preferred /120 |
| --- | ---: | ---: | ---: | ---: |
| CN | 9 | 0 | 0 | 85 |
| diagonal | 26 | 3 | 1 | 92 |
| triangle | 26 | 1 | 1 | 89 |
| preserve | 24 | 0 | 0 | 93 |
| voice | 0 | 0 | 0 | 94 |
| clauses | 0 | 0 | 0 | 88 |

The two-combination and three-combination students each gained 24 individual successes relative to CN and lost seven. All paired passes came from the same word-grouping family. Their 95% intervals for the individual change were −0.83 to +6.67 and −0.83 to +6.39 percentage points respectively. On this panel, 576 of 720 answers from `voice` and 710 from `clauses` began with `scores =`. Neither completed an entire task correctly. The strong performance of these two students on rephrased tasks from the exercise grammar did not carry over.

### What survived a language audit?

After the exam was sealed, the assistant read the prompts and registered wording concerns before inspecting any model answers or scores for the panel. In one family a request said to take the most frequent values, while both reference programs took the least frequent values. Another implied a list length limit without saying to truncate the result. Two more could have been clearer about the nesting of tuples or the ordering of exact ties.

We kept every primary score. We also reported subsets with the two clearer issues removed and all four questionable families removed, reducing the denominators to 648 individual attempts and 324 pairs, or 576 attempts and 288 pairs. In a separate check each model answered the four clarified families again, with unchanged tests. All six models had zero passes on these particular cases with either wording. Across all these checks, the numbers of successful programs and pairs stayed identical to the table.

A further implementation of each intended rule checked both original reference programs against 4,908 initial inputs and 4,706 additional inputs across the 120 specifications. The references agreed with those intended rules. Rechecking the students' positive answers with the additional inputs did not remove a pass on the blind test. A similar follow-up on the earlier structural confirmation removed one pass on an auxiliary, non-target cell, leaving the reported hidden-cell and new-combination scores unchanged.

## Reading the results

The largest gain was diagnostic. We could identify when a model used the wrong quantity for a comparison, and teach it to perform the calculation in familiar formats. The data did not establish a general improvement in following new programming specifications. In particular, the examples, the wording, and the distribution of tasks all need separate controls. The original CN remains a useful baseline. The [preserve BF16 release](https://huggingface.co/TightX/code-llm-1b-preserve) is separate from the October mix42 release.

The tokenizer also explains a practical limitation. With the same 72 short interface probes on CN and each of the five students in the confirmation panel, every completion ended with the model's own `<eos>` token, ID 4. Across those six models, none of 72 explicit Markdown requests returned a closed code block containing the requested function. These are repeated probes of 12 short exercises. A code-completion interface still suits these models better than a generic chat template.

Intervals throughout the study are nominal 95% paired bootstrap intervals from 24,000 draws. Related cells, numbers, indentation settings and seeds were kept together within each sampled unit. They measure sensitivity to the questions used and do not account for retraining with different random seeds or all the exploratory comparisons. We saved one full-precision endpoint per run and checked that every tensor matched the saved copy. The original weights and local training files we verified retained their hashes. The full pretraining corpus on network storage was unavailable for this audit.

The [December 20–21 intervention study](1b-causal-edit.md) followed up the 38/64 versus 4/64 wording difference in `voice`. It tested the opening token, individual transformer blocks and static weight edits on separate copies of `voice` and `anchored`.

[Aggregated measurements and model checksums](1b-31b-rule-transfer.json) · [Earlier fixed-pretraining study](1b-31b-followup.md) · [Benchmark index](README.md)
