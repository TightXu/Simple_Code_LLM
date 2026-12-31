# 1B specification-following experiments

December 8–14, 2026 · [Evaluation protocol](README.md#generation-and-test-protocol) · [Checkpoint comparisons](1b-31b-checkpoints.csv) · [Next experiments](1b-31b-followup.md)

Each pair keeps the function signature fixed and changes the requirement. Both generated implementations must pass. This log includes follow-ups that failed to improve on their starting checkpoint.

| Stage | Comparisons |
| --- | --- |
| Initial selection | [A and B](#december-8-follow-up) · [I and Q](#december-11-family-holdout) · [Training data controls](#december-11-matched-sft-comparisons) |
| Output and supervision | [Restatements](#generating-a-restatement-before-or-after-the-code) · [Self-generated solutions](#learning-from-additional-answers-sampled-from-q) · [Competing tokens](#the-first-token-that-differs-between-two-correct-programs) |
| Transfer checks | [Source overlap](#two-independent-descriptions-of-the-same-source-program) · [Program outputs](#predicting-return-values-from-code-or-a-written-requirement) · [External model](#a-size-comparison-on-the-same-original-requirements) |
| Independent tests | [Wording changes](#earlier-checkpoints-and-transfer-across-wordings) · [Eight checkpoints on the same panel](#eight-checkpoints-on-a-fresh-set-of-20-original-families) · [OpenCoder](#opencoder-follow-up-on-another-20-original-families) |

## December 8 follow-up

Two additional 1B models started from the unedited merged base. Run A paired different wordings of the same requirement. Run B paired different requirements under the same function signature. Both ran for 2,801 steps. The original development problems selected step 1,050 in each run before the held-out families or HumanEval were scored. Each public test score below counts successful executions. [Checkpoint hashes and independently checked totals](1b-specification-sft.json)

| Model | Project /55 | HumanEval original /164 | Sum /219 | HumanEval with four spaces /164 | Original paired trials /288 | Paired trials after extra cases /288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Released mix42 | 31 | 0 | 31 | 22 | 0 | 0 |
| A, same rule in two wordings | 35 | 26 | 61 | 23 | 5 | 1 |
| B, different rules under one signature | 35 | 27 | 62 | 26 | 5 | 1 |

On the original HumanEval prompts, mix42 generated an end-of-sequence token first on all 164 tasks. A and B each produced a nonempty continuation on all 164 prompts. With the four initial spaces supplied, B gained four passes over mix42. The original task pairs used 16 held-out families, three parameter settings, two indentation conditions and three seeds. Both implementations had to pass for a trial to count. An incorrect initial value for a maximum prompted a second check of the saved answers with 28 additional inputs per problem. [Original and expanded test results](1b-specification-sft.json)

## December 11 family holdout

The next SFT experiments used 22 development families, 16 historical families, and 20 new families held out before training. In each family, three parameter settings each define two different requirements under the same Python signature. Each requirement receives one completion at each of three seeds and two indentation settings. A paired pass requires both implementations to pass all their respective tests at the same parameter, seed and indentation. Family coverage counts any family with at least one paired pass.

The development comparison selected step 576 of run I before the new families or HumanEval were scored. It started from the unedited 1B merged base and had consumed 18,874,368 SFT input tokens at that step. On development it passed 266/792 individual attempts and 97/396 paired trials across 8/22 families. On the new families, all 18 paired passes came from one family. The historical results had already informed earlier experiments, so they appear in their own column below.

| Checkpoint | Development paired /396 | Historical paired /288 | New individual /720 | New paired /360 | New families with a paired pass /20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released mix42 | 1 | 0 | 16 | 0 | 0 |
| A, step 1,050 | 30 | 1 | 60 | 11 | 1 |
| B, step 1,050 | 28 | 1 | 62 | 12 | 1 |
| I, step 576 | 97 | 44 | 47 | 18 | 1 |

The 20 families are the independent units in this comparison. Compared with mix42, checkpoint I gained 5.0 percentage points on paired trials. The 95% interval from a paired bootstrap over families was 0.0 to 15.0 percentage points. The predeclared transfer goal was 70% individual passes, 50% paired passes and at least one paired pass in 70% of families. [Locked counts, checkpoint hashes and family-level comparisons](1b-original-generalization.json)

| Checkpoint | Project signature /55 | Project instruction /55 | HumanEval original /164 | HumanEval with four spaces /164 | Project signature + original HumanEval /219 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released mix42 | 31 | 42 | 0 | 22 | 31 |
| A, step 1,050 | 35 | 40 | 26 | 23 | 61 |
| B, step 1,050 | 35 | 42 | 27 | 26 | 62 |
| I, step 576 | 26 | 42 | 25 | 20 | 51 |

The December 8 controls reproduced their expanded historical scores and their project and HumanEval scores. The combined score adds the project signature passes and the original HumanEval passes. The instruction and four-space columns show the paired prompt-format controls. [December 11 results](1b-original-generalization.json)

### December 11 follow-up with original source descriptions

Run Q continued from I, step 576, using training examples that included requests from separate source records for nearly identical programs. The development comparison selected Q at step 384. It passed 31 more individual attempts and five more paired trials than I, while the number of families with a paired pass fell from eight to seven. The difference in paired pass rate was +1.3 percentage points, with a 95% interval of −5.3 to +7.8 from resampling the 22 families. [Checkpoint hashes, counts and paired interval](1b-sft-language-followup.json)

| Checkpoint | Development individual /792 | Development paired /396 | Families /22 | Project signature /55 | Project instruction /55 | HumanEval original /164 | HumanEval four spaces /164 | Combined /219 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| I, step 576 | 266 | 97 | 8 | 26 | 42 | 25 | 20 | 51 |
| Q, step 384 | 297 | 102 | 7 | 36 | 41 | 27 | 25 | 63 |

### December 11 matched SFT comparisons

The A and Q runs shared the same training examples, optimizer settings and seed for 512 steps. Each example group paired two different requirements under one signature and included two independently written descriptions of each requirement. A improved from 30 to 52 paired development passes. Q fell from 102 to 78. The next two runs both started from Q and balanced four input types. T learned from the code alone. U also saw comments showing actual intermediate values in 3,488 answers. Each row reports the checkpoint chosen for the full three-seed comparison. [Scores, checkpoint hashes and paired intervals](1b-sft-curriculum-comparisons.json)

| Run and starting point | Individual /792 | Paired /396 | Families /22 | Project signature /55 | Project instruction /55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R, step 384, from Q | 264 | 78 | 6 | 30 | 38 |
| S, step 128, from A | 160 | 52 | 4 | 26 | 40 |
| T, step 384, from Q | 280 | 99 | 8 | 34 | 41 |
| U, step 288, from Q | 271 | 89 | 7 | 33 | 41 |

T covered one more family than Q and passed three fewer paired trials. Q retained the highest paired count. U's paired pass rate was 2.5 percentage points below T's. The 95% interval from resampling task families was −6.3 to +0.3 points. [Matched development results](1b-sft-curriculum-comparisons.json)

### Two passes over ordinary code

Run V started from the unedited merged base and trained twice on 46,024 distinct programs with verified source tests. Across 500 steps it read 16,384,000 input tokens. Step 125 led the four checkpoints in the greedy screen. In the three-seed comparison it passed 88/792 individual requests and 20/396 pairs across 4/22 development families. Q retained the lead with 102/396 pairs. V trailed Q by 20.7 percentage points on paired trials, with a 95% family-bootstrap interval of 6.8 to 36.1 points behind. [Scores and checkpoint hashes](1b-sft-curriculum-comparisons.json)

The final V checkpoint did better on a separate set of 64 source functions held out by code structure. It passed seven functions with the original indentation and eight with four spaces, covering eight distinct functions. The merged base and Q each passed zero at both endpoints. [Source-function transfer results](1b-sft-curriculum-comparisons.json)

### Composed tasks and their component programs

A follow-up to SFT checkpoint A used two-step tasks and separate exercises on both of their component operations. Each pass covered 4,668 groups. Run W reached 160/792 individual and 33/396 paired original development passes, compared with 125 and 30 for A. Its paired gain over A was 0.8 percentage points, with a 95% family-bootstrap interval from −2.3 to +3.8 points. Q kept the lead at 102/396. [Development scores and paired intervals](1b-sft-curriculum-comparisons.json)

W showed a larger change when the learned rules appeared under a new description. Across 18 previously trained families and 72 pairs of requests, A passed both rules twice, Q four times and W eight times. These descriptions were held out from W. [Third-wording checks](1b-sft-curriculum-comparisons.json)

### Two correct answers for the same training request

Q failed on 604 descriptions of 568 training programs. For each one, either Q or A had written a passing implementation under a different description from a separate source record. X learned the source implementation on the failed wording. Y learned the passing model output. The two implementations had different syntax trees in 469 cases. Each run started from Q, read 6,291,456 input tokens and used the same replay examples and total training weight per update. [Training and checkpoint records](1b-sft-curriculum-comparisons.json)

| Checkpoint | Individual /792 | Both rules /396 | Families /22 | Project signature /55 | Project instruction /55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting Q, step 384 | 297 | 102 | 7 | 36 | 41 |
| X, step 48, source implementation | 279 | 96 | 7 | 32 | 41 |
| Y, step 48, passing model output | 269 | 91 | 7 | 31 | 45 |

Step 48 led the four checkpoints in both runs. In the three-seed comparison Y passed five fewer original pairs than X and four more project instruction trials. Y's paired development rate was 1.3 percentage points below X's, with a 95% family-bootstrap interval from 7.3 points below to 3.3 above. Q remained the selected checkpoint. [Paired comparisons](1b-sft-curriculum-comparisons.json)

A separate test covered two descriptions of each of 162 source programs excluded from X and Y. Earlier checkpoints may have seen these programs. With the same prompts, greedy batch layout and execution tests, Q solved both descriptions for 72 programs. X gained 13 programs and lost 21 relative to Q, and Y gained 12 and lost 20. Both finished at 64/162. [Matched source-program checks](1b-sft-curriculum-comparisons.json)

### Ordinary programs before paired requirements

P learned the paired requirements directly from the unedited merged base. Z first completed two passes over 46,024 ordinary source programs. The second stage then used the same optimizer reset, seed, learning rate, training sequence and token weights as P. Both runs screened six checkpoints and selected step 768, after 25,165,824 second-stage input tokens. Z had received another 16,384,000 input tokens in its first stage. [Checkpoint digests and matched screens](1b-sft-curriculum-comparisons.json)

| Checkpoint | Individual /792 | Paired /396 | Families /22 | Project signature /55 | Project instruction /55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V, end of the ordinary-code stage | 74 | 10 | 4 | 18 | 40 |
| P, step 768 from the base | 273 | 92 | 7 | 28 | 42 |
| Z, step 768 after ordinary code | 256 | 96 | 8 | 31 | 36 |
| Q, previous selection | 297 | 102 | 7 | 36 | 41 |

Paired training brought the ordinary-code checkpoint from 10 to 96 paired passes. Z finished four pairs ahead of P, a gain of 1.0 percentage point with a 95% family-bootstrap interval from −3.0 to +6.6 points. Z covered one more family than Q and passed six fewer pairs. The registered selection rule kept Q. [Scores and paired intervals](1b-sft-curriculum-comparisons.json)

### Training on closely related source requirements

The next run continued from Q with pairs of real programs whose source descriptions ask for similar but measurably different results. On 229 source pairs omitted from this training, Q solved 25 pairs and AA at step 44 solved 33. The pairs share some source programs. On the 22 original development families AA passed 94/396 pairs, down from Q's 102/396. AA passed 48/55 project instruction attempts to Q's 41/55. The development comparison retained Q. [Training, source controls and development counts](1b-sft-curriculum-comparisons.json)

### Second independent original-family test

After selection, Q, its parent checkpoint I and the released mix42 were evaluated on the same 20 fresh families. The four input types contributed five families each. Two separate implementations had to agree during qualification, and all 240 reference completions passed within the model's 256-token limit. The table counts executions with the same two indentation settings and three seeds for all three models. [Panel identity and verified counts](1b-sft-language-followup.json)

| Checkpoint | Individual /720 | Both rules /360 | Families with both rules passed /20 |
| --- | ---: | ---: | ---: |
| Released mix42 | 2 | 0 | 0 |
| I, step 576 | 54 | 3 | 1 |
| Q, step 384 | 81 | 2 | 1 |

Q passed 79 more individual attempts than mix42, an increase of 11.0 percentage points with a 95% family-bootstrap interval of +5.0 to +17.9. Against I the individual gain was 3.75 points with an interval of −2.36 to +10.28. Q passed one fewer pair than I. The paired difference was −0.28 points with an interval of −2.50 to +1.67. I's earlier 18/360 came from a separate set of families. All 2,160 submissions in this table were re-executed. [Paired comparisons and checkpoint identities](1b-sft-language-followup.json)

### Generating a restatement before or after the code

On 141 training requests Q had missed, supplying a second authentic description led to 63 correct completions. Repeating the original description led to 32. On a harder set of 160 programs that both Q and an earlier checkpoint had missed in both wordings, those counts fell to 13 and 11. Eight unassisted samples per program yielded at least one correct answer on 58 of the 160. Individual draws solved 9 to 19. [Source controls and per-draw counts](1b-sft-curriculum-comparisons.json)

AC and AD trained from Q for 160 steps each, with identical data, order and learning rate. For 1,397 source programs the training answer included an alternate authentic description as a Python comment. AC placed the comment before the code and AD placed it after the code. Both checkpoints received only the ordinary programming request at evaluation. [Training and selection records](1b-sft-curriculum-comparisons.json)

| Checkpoint | Individual /792 | Both rules /396 | Families /22 | Project signature /55 | Project instruction /55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q, step 384 | 297 | 102 | 7 | 36 | 41 |
| AC, step 32, comment first | 181 | 40 | 8 | 29 | 44 |
| AD, step 64, code first | 268 | 88 | 6 | 34 | 44 |

AD finished 14 pairs behind Q. The paired difference was −3.54 percentage points, with a 95% family-bootstrap interval from −7.58 to −0.25. The development comparison retained Q. [Counts and intervals](1b-sft-curriculum-comparisons.json)

The post-selection analysis revisited 141 training-source requests that Q had missed. With the original request alone, AC solved 34 and AD solved 48. Another 162 source programs had been withheld from these two runs along with both of their authentic descriptions. Q wrote working code under both descriptions for 72 programs, AC for 39 and AD for 69. [Execution and comment counts](1b-sft-curriculum-comparisons.json)

### Choosing and generating code on the same original prompts

This diagnostic reused Q's already scored 20-family panel. Given both reference programs and both requirements, the unedited base matched 116/120 pairs correctly and Q matched 120/120. Looking at each prompt on its own, both requirements favored their respective correct reference in 37/120 pairs for the base and 78/120 for Q. A lexical overlap count distinguished 42 pairs and tied on 78. [Reference-choice results](1b-sft-language-followup.json)

| Inference procedure | Individual /240 | Both rules /120 | Families /20 |
| --- | ---: | ---: | ---: |
| Unedited base, greedy | 3 | 0 | 0 |
| Q, greedy | 27 | 0 | 0 |
| Q, first random sample | 24 | 3 | 2 |
| Q, highest mean log probability among its nine candidates | 42 | 3 | 2 |
| Q, mean log probability adjusted by a neutral prompt | 18 | 1 | 1 |

The two scoring rules used only one requirement and Q's own generated candidates. Picking the highest mean log probability added 6.25 percentage points over greedy on individual attempts, with a 95% family-bootstrap interval of +0.42 to +12.92. Looking back with the execution tests, eight sampled answers contained a passing program for 69/240 prompts. In 9/120 pairs both rules passed in the same draw. Selecting a different draw for each rule could cover 17/120 pairs across five families. These measurements use one greedy run and additional inference on a previously scored panel. [Raw procedure, counts and family intervals](1b-sft-language-followup.json)

On the same 240 prompts, the pretrained Qwen2.5-Coder-0.5B base passed 1/240 with one greedy answer and 0/120 rule pairs. Applying the project's 256-token limit to its decoded answers gave the same result. It used its own tokenizer and CPU inference backend. The models also differ in pretraining, which limits what this check can tell us about model size. [Execution and decoding settings](1b-sft-language-followup.json) · [Upstream checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B/tree/8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301) · [F16 conversion](https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-GGUF/tree/01c1b8072277dfbfd0d051ec95b7a43bb23d2f6a)

### Learning from correct answers to the identical request

For 266 training requests Q had missed, earlier checkpoints produced answers that passed the original and additional execution tests. The training set also retained 540 requests Q had solved. AE learned the documented reference answers. AF learned the answers the models had actually written to those exact requests. Both started from Q and trained for 64 updates, or 2,097,152 input tokens, with matched question order, per-question loss weight and learning rate. [Verified targets and training records](1b-sft-curriculum-comparisons.json)

| Checkpoint | Individual /792 | Both rules /396 | Families /22 | Project signature /55 | Project instruction /55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q, step 384 | 297 | 102 | 7 | 36 | 41 |
| AE, step 32, documented answers | 299 | 101 | 8 | 34 | 40 |
| AF, step 16, successful model answers | 271 | 94 | 6 | 28 | 40 |

Q retained the lead on the prespecified paired criterion. AE's paired rate was 0.25 percentage points below Q, with a 95% family-bootstrap interval of −2.27 to +2.02 points. The post-selection test covered 131 real source programs held out of both runs. Each program had one requirement presented at two indentation boundaries. Q solved 51 programs at both boundaries, AE solved 46 and AF solved 40. The unedited base and mix42 each solved zero at both boundaries. [Development and supplementary execution results](1b-sft-curriculum-comparisons.json)

### Learning from additional answers sampled from Q

Of 1,536 ordinary training problems, Q missed 1,113 on its first greedy attempt. Eight further samples per missed problem recovered 251 answers that passed execution checks. Two matched runs from Q used these answers alongside 391 greedy successes. Both runs received 64 optimizer updates and 2,097,152 input tokens. AH also learned to preserve Q's output probabilities on selected positions in its earlier successes.

| Checkpoint | Individual /792 | Both rules /396 | Families /22 | Project signature /55 | Project instruction /55 | HumanEval original /164 | HumanEval four spaces /164 | Combined /219 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q, step 384 | 297 | 102 | 7 | 36 | 41 | 27 | 25 | 63 |
| AG, step 32 | 272 | 101 | 8 | 31 | 39 | — | — | — |
| AH, step 32 | 288 | 102 | 8 | 30 | 41 | 26 | 27 | 56 |

The registered selection rule first compared paired passes, then the number of families with at least one paired pass. AH tied Q on the first measure and gained one family on the second. The 95% family-bootstrap interval for the change in paired pass rate was −2.78 to +2.02 percentage points. The combined score uses project signature completions and original HumanEval. The execution check covered all 656 HumanEval submissions for Q and AH across the two indentation conditions. On the original prompts AH gained three tasks and lost four. With four spaces it gained four and lost two. [Selection and public score records](1b-sft-curriculum-comparisons.json)

On the 251 earlier greedy failures used in training, AG could now solve 78 unaided and AH could solve 80. Of the 391 previously solved training requests, AG retained 342 and AH retained 357. On the separate 131 held-out source functions, both indentation formats passed for 51 functions with Q, 40 with AG and 43 with AH. [Source-program execution counts](1b-sft-curriculum-comparisons.json)

The post-selection comparison reused the 20 original families previously reported for Q. AH passed 99/720 individual attempts to Q's 81/720. Paired passes fell from 2/360 to 0/360. The individual gain of 2.50 percentage points had a 95% family-bootstrap interval of −1.11 to +6.11. All 1,440 programs were executed again. This panel had already been opened for Q. [Matched original-family retest](1b-sft-curriculum-comparisons.json)

### Applying a real scalar algorithm to a collection

Training continued from AH for 256 updates on paired requirements about order, counts or positions in a collection. Each task applied a real scalar algorithm to its elements. Python and SQLite implementations independently checked the answers. The training data covered 226 underlying algorithms, with another 46 held out. Each transfer trial required the model to implement two different collection rules. On the 46 held-out algorithms, AH passed 0/92 paired trials and AI at step 128 passed 26/92. On a sample of 46 training algorithms, the counts were 0/92 and 79/92. [Source-group results](1b-sft-curriculum-comparisons.json)

| Checkpoint | Individual /792 | Both rules /396 | Families /22 | Project signature /55 | Project instruction /55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AH, step 32 | 288 | 102 | 8 | 30 | 41 |
| AI, step 128 | 148 | 40 | 4 | 35 | 40 |

AH retained the lead on original development tasks. AI's paired pass rate fell by 15.66 percentage points, with a 95% family-bootstrap interval from −29.29 to −4.55. All 16,384 collection training answers began with the same nested helper, `def key_of`. Its definition took up 49.55% of the collection loss weight. In 264 greedy original development answers, AH used this opening zero times. AI at step 128 used it 51 times, and all 51 failed execution tests. [Development comparison and answer-opening audit](1b-sft-curriculum-comparisons.json)

### Learning a complete solution after a code prefix helped

Q had missed 467 ordinary training programs in a greedy run and eight samples. Given the first 12 tokens of the source solution, it completed 49 correctly in one greedy attempt. Given the same number of tokens from an incorrect program with the same signature, it solved zero. Additional samples yielded 73 complete solutions that passed the source checks. Training continued from AH for 96 updates on the full requests with their code prefixes removed. AJ learned the documented answers and AK learned the model-generated answers. The two runs shared the same requests, background programs, training budget and total supervision weight for each request. [Data, protocol and source executions](1b-sft-curriculum-comparisons.json)

| Checkpoint | Original individual /792 | Original pairs /396 | Families /22 | Project signature /55 | Project instruction /55 | Previously missed source requests /73 | Previously held sources, both indentations /131 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AH, step 32 | 288 | 102 | 8 | 30 | 41 | 1 | 43 |
| AJ, step 48, documented answers | 213 | 75 | 7 | 29 | 31 | 27 | 46 |
| AK, step 48, model-generated answers | 211 | 76 | 6 | 29 | 31 | 29 | 49 |

The source columns use one greedy answer with no hint. Both runs acquired some of the trained programs and gained a few previously held source functions. On 386 rehearsal requests, AH solved 352, AJ solved 340 and AK solved 336. AH retained the original development lead. Relative to AH, the 95% family-bootstrap intervals for the paired rate differences were −19.95 to +3.79 percentage points for AJ and −19.70 to +4.04 for AK. [Locked development and supplementary scores](1b-sft-curriculum-comparisons.json)

### Recognizing a correct program and writing one unaided

For 67 pairs of ordinary requests, code that failed one requirement solved the other. The split reserved 17 pairs and used the other 50 for training. Both models learned the same complete, correct programs for 72 updates. AM also learned to give the correct program a higher score than the one for the other request. Each source request was evaluated at two indentation boundaries. [Source checks and training settings](1b-sft-curriculum-comparisons.json)

| Checkpoint | Original individual /792 | Original pairs /396 | Families /22 | Chose correct code on trained requests /200 | Chose correct code on held requests /68 | Wrote both programs unaided on held requests /34 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AH, step 32 | 288 | 102 | 8 | 100 | 32 | 2 |
| AL, step 48, correct programs | 220 | 74 | 7 | 133 | 33 | 2 |
| AM, step 72, correct programs and ranking | 196 | 63 | 8 | 177 | 36 | 1 |

The ranking objective improved recognition on the training requests. The gain was much smaller on held requests, and both finalists lost original paired passes. Relative to AH, the 95% family-bootstrap intervals for the paired rate differences were −14.90 to −1.01 percentage points for AL and −20.20 to −1.52 for AM. AH remained the selected checkpoint. [Locked results and both source tests](1b-sft-curriculum-comparisons.json)

### Two implementations of the same collection rules

This comparison reused the 324 collection-rule pairs for which two implementations agreed with an independent SQL reference. AN learned answers with a nested helper. AO learned the same behavior with the calculation written directly inside the enclosing function. Both runs started from AH and read the same requests, 1,536 pairs from Q's earlier training and 8,630 ordinary programs. The collection answers accounted for 6.76% of the total supervision weight. Each run took 96 updates and 3,145,728 input tokens. [Training and evaluation records](1b-sft-curriculum-comparisons.json)

| Checkpoint | Individual /792 | Both rules /396 | Families /22 | Project signature /55 | Project instruction /55 | HumanEval original /164 | HumanEval four spaces /164 | Combined /219 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AH, step 32 | 288 | 102 | 8 | 30 | 41 | 26 | 27 | 56 |
| AN, step 48 | 292 | 104 | 6 | 34 | 45 | — | — | — |
| AO, step 72 | 282 | 104 | 8 | 33 | 42 | 28 | 32 | 61 |

Both finalists gained two original development pairs over AH. AO won the tie because it solved pairs in eight families. Its paired pass rate was 0.51 percentage points above AH, with a 95% family-bootstrap interval from −8.59 to +8.33 points. The public test ran after this choice. Q's earlier combined score was 63/219. [Locked comparisons](1b-sft-curriculum-comparisons.json)

On the same 20 original families reported earlier, Q, AH and AO passed 81, 99 and 61 of 720 individual attempts. They solved both requirements in 2, 0 and 3 of 360 trials. AO's three successes all came from one family. Relative to AH the individual pass rate fell 5.28 percentage points, with a 95% family-bootstrap interval from −12.36 to +1.39. All 2,160 programs were re-executed for this comparison. These families had been opened for Q before AO was trained. [Matched retest evidence](1b-sft-curriculum-comparisons.json)

Another test applied the collection rules to 73 omitted pairs built from 15 underlying algorithms. Each pair was tested under two prompt wordings. AH and AN solved 0/146 paired trials. AO solved 3/146 across two of the 15 algorithms. On 73 comparable pairs from training, the counts were 0, 4 and 6 of 146. [Training and omitted algorithm groups](1b-sft-curriculum-comparisons.json)

### The first token that differs between two correct programs

On 129 source pairs AH received the shared beginning of both correct answers. With the next token from the requested solution also supplied, AH finished 153/516 programs correctly. With the other request's token it finished 54/516. A training comparison used a separate set of 155 source pairs and held out 41. AP and AQ started from AO, read the same programs in the same order, and each trained for 96 updates. AQ had an additional loss encouraging the correct next token to outscore its alternative at 768 positions. The initial screen selected step 24 for each model. [Experiment and source checks](1b-sft-curriculum-comparisons.json)

| Checkpoint | Individual /792 | Both /396 | Families /22 | Signature /55 | Instruction /55 | HumanEval original /164 | HumanEval four spaces /164 | Combined /219 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AO, step 72 | 282 | 104 | 8 | 33 | 42 | 28 | 32 | 61 |
| AP, step 24 | 281 | 102 | 7 | 33 | 41 | — | — | — |
| AQ, step 24 | 295 | 113 | 9 | 32 | 39 | 28 | 32 | 60 |

Across the 22 development families, AQ gained pairs in three, lost pairs in five and tied in fourteen relative to AO. Its largest gain was 13 pairs in one family. Overall the paired pass rate rose 2.27 percentage points, with a 95% family-bootstrap interval of −2.27 to +9.85. AQ was locked before HumanEval. [Development and public results](1b-sft-curriculum-comparisons.json)

All 2,160 programs from Q, AO and AQ were re-executed on the same previously opened 20-family panel. Their individual counts were 81, 61 and 85 out of 720. Their paired counts were two, three and two out of 360, each in just one family. AQ gained 3.33 percentage points on individual attempts over AO, with a 95% paired family-bootstrap interval of +0.28 to +7.50. Against Q the individual gain was 0.56 points, with an interval of −5.14 to +5.42. [Same-panel counts and intervals](1b-sft-curriculum-comparisons.json)

With the shared code prefix supplied, AO, AP and AQ chose the right next token for both requirements in 189, 192 and 221 of 310 training trials. Writing both programs unaided produced 70, 71 and 70 paired passes. On the 41 omitted source pairs, tested under two indentation formats, token choices were correct on both sides in 56, 56 and 57 of 82 trials. All three models wrote both complete programs correctly in 27/82. [Source execution and token choices](1b-sft-curriculum-comparisons.json)

On Q's previously opened 20 original families, the same supplied-prefix check used 120 pairs. AO, AP and AQ each favored the correct joint assignment on 114/120. Judging each requirement independently, the respective counts with both correct were 48, 48 and 49. [Old-panel token logit checks](1b-sft-language-followup.json)

A separate check compared the public Qwen2.5-Coder-0.5B base and instruction-tuned weights on the 240 prompts with one greedy attempt per prompt. In raw code completion the base solved 1/240 individual prompts and 0/120 pairs. The instruction model solved 12/240 and 1/120. On these same single-draw inputs the project's base and Q solved 3/240 and 27/240 individual prompts and zero pairs each. These architectures, tokenizers and training histories differ. [Paired results and generation settings](1b-sft-language-followup.json) · [Upstream instruction model](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/ea3f2471cf1b1f0db85067f1ef93848e38e88c25)

When asked for a complete function using its own chat template, the public instruction model started all 240 replies with Markdown code fences and used all 256 output tokens in 191 replies. Submitting the entire reply or removing one enclosing fence both gave zero passes. A later format check executed the first closed Python block from each reply and found 5/240 individual and 1/120 paired passes. [Archived answer and format counts](1b-sft-language-followup.json)

### Spreading ordinary programs across the same 96 updates

AP consumed its 8,630 multiargument programs by update 55. AR spread exactly those programs across all 96 updates, 89 or 90 per update. Both runs started from AO and kept their other training examples in the same microbatches. Both selected step 24 in the initial screen. By that point AP had seen 3,855 ordinary programs and AR had seen 2,159. [Training stream comparison](1b-sft-curriculum-comparisons.json)

| Checkpoint | Individual /792 | Both /396 | Families /22 | Signature /55 | Instruction /55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AP, step 24 | 281 | 102 | 7 | 33 | 41 |
| AR, step 24 | 269 | 97 | 8 | 33 | 39 |
| AQ, step 24 | 295 | 113 | 9 | 32 | 39 |

Relative to AP, AR lost five paired passes and reached one additional family. Its paired pass rate was 1.26 percentage points lower, with a 95% family-bootstrap interval from −4.55 to +1.26. AQ retained the lead on original development pairs. [Same-step comparison and checkpoint decision](1b-sft-curriculum-comparisons.json)

For each model the 720 saved programs were also run on all 29,352 original input cases. The two requirements gave different answers on 20,340 of those cases. Q, AO and AQ returned the requested answer on 4,166, 3,537 and 4,209 of them. Of AQ’s 635 failed programs, 388 got none of their distinguishing inputs right and only 11 passed at least 80% of their inputs. Of those 388 programs, 28 passed every test for the sibling requirement. [Input-level execution counts](1b-sft-language-followup.json)

Answers were then paired by function, input, indentation and sampling seed. Of 360 AQ pairs on those previously opened families, 356 completed the input-by-input comparison and four timed out. On 10,030 inputs where the specifications required different outputs, the two AQ programs produced different valid values 6,410 times. Both values were correct 669 times, reversed 223 times and otherwise different 5,518 times. Another 913 yielded the same valid value, and 2,707 lacked a valid typed result from at least one program. Only two pairs passed every original test for both requirements. [Paired execution counts on the previously opened families](1b-sft-language-followup.json)

The analysis also covered all six existing candidates for each of the 120 distinct requirements on this open test. Q, AO and AQ produced at least one fully correct program for 28, 20 and 26 requirements. An oracle allowed to pick a complete answer separately for each side could solve 4, 2 and 5 of the 60 requirement pairs. For 91 of AQ's 120 requirements, at least one input defeated all six candidates. Four executions timed out across three further requirements, leaving their input coverage unresolved. [Coverage across the fixed candidate sets](1b-sft-language-followup.json)

### Two independent descriptions of the same source program

AS and AT trained from AQ on the same 571 programs, each with two independently written descriptions. AS learned the verified code. AT also matched a teacher's token probabilities at selected positions. Each model trained for 192 updates and 6,291,456 input tokens. Another 148 programs formed a source check for this round. [SFT settings and source tests](1b-sft-curriculum-comparisons.json)

| Checkpoint | Original individual /792 | Both requirements /396 | Families /22 | Signature /55 | Instruction /55 | Both descriptions of a held source /148 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AQ, step 24 | 295 | 113 | 9 | 32 | 39 | 65 |
| AS, step 96 | 283 | 100 | 7 | 34 | 40 | 64 |
| AT, step 192 | 272 | 95 | 7 | 33 | 38 | 61 |

AQ retained the lead after three-seed evaluation. On the 49 held source programs with a third independent description, AQ, AS and AT passed all three descriptions for 21, 21 and 20 programs. On original development pairs, AT trailed AS by 1.26 percentage points, with a 95% family-bootstrap interval of −4.80 to +1.01. [Source and original-family comparisons](1b-sft-curriculum-comparisons.json)

These 148 programs were held out of the new wording supervision. Matching the full function after renaming local identifiers and retaining literal values identified earlier SFT implementations for 134 of them. The earlier training code passed all 627 checks across the matched sources and their descriptions. All 345 saved answers from each checkpoint were re-executed. The other 14 had no confirmed full-function match in the audited training samples. [Training exposure and recomputed groups](1b-sft-curriculum-comparisons.json)

| Programs solved under both descriptions | AQ, step 24 | AS, step 96 | AT, step 192 |
| --- | ---: | ---: | ---: |
| Earlier SFT implementation confirmed, out of 134 | 62 | 61 | 59 |
| No confirmed match in this audit, out of 14 | 3 | 3 | 2 |

The audit also traced the wording itself. For 26 programs, one of the first two descriptions appeared in full in an earlier AQ training prompt. One more program matched only its third description. A broader check covered all 292,931 records from seven SFT stages, including examples with zero loss, code shown in a prompt and programs with the same structure but different constants. Eleven of the 148 programs had no match under these checks. AQ, AS and AT solved both descriptions for 3, 3 and 2 of those eleven. [Native input and source traces](1b-sft-curriculum-comparisons.json)

For a separate check after the Base-versus-SFT comparison, the analysis screened 2,225 pairs of independently recorded source requests and their implementations against those seven stages. The final panel contained 61 programs across four input types. All 122 prompt-and-reference combinations passed the original typed examples and extra inputs. Each program also had a same-type alternative that returned incorrect values on at least two documented inputs. These checks cover the audited SFT inputs. Other implementations of the same behavior and exposure during pretraining remain possible. [Source selection and execution controls](1b-sft-curriculum-comparisons.json)

The next search covered those other implementations in AQ's actual SFT history. The same BM25 search covered 100,010 distinct earlier requirements for both sets below. Each candidate was a complete previously supervised function, renamed to the requested entry point. A source pair contains two descriptions of the same behavior. An original pair asks for two different behaviors. [Matched retrieval evidence](1b-sft-curriculum-comparisons.json)

| Previously trained code | Source descriptions /122 | Source pairs /61 | Opened original requirements /120 | Original pairs /60 |
| --- | ---: | ---: | ---: | ---: |
| First retrieved implementation | 68 | 29 | 0 | 0 |
| Any of eight retrieved implementations per requirement | 109 | 51 | 0 | 0 |

For 58 of the 61 source programs, at least one description retrieved an earlier implementation that passed the source tests. All 58 also passed a second check against both source references, across 3,709 additional inputs. Passing implementations for 22 came from checkpoint I and another 36 from Q. Future checkpoint scores on this source panel distinguish those 58 from the other three. On the opened original questions, all 960 retrieved implementations failed the full specification. Searching eight candidates per requirement leaves open what another implementation could do. [Earlier SFT solutions and independent execution checks](1b-sft-curriculum-comparisons.json)

### Predicting return values from code or a written requirement

AU and AV started from AQ and learned the same correct implementations and return values. For the return-value exercise, AU saw the implementation and AV saw the written requirement. They each trained for 256 updates and 8,388,608 input tokens. Step 64 won each four-checkpoint screen. [Matched training streams and checkpoint selection](1b-sft-curriculum-comparisons.json)

| Checkpoint | Original individual /792 | Both requirements /396 | Families /22 | Signature /55 | Instruction /55 | Held iterator pairs /432 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AQ, step 24 | 295 | 113 | 9 | 32 | 39 | 0 |
| AU, step 64 | 213 | 75 | 6 | 34 | 43 | 12 |
| AV, step 64 | 207 | 74 | 6 | 35 | 41 | 9 |

Both trained models improved on the 216 held iterator combinations, each tested in two prompt forms. On the separate request-to-return task they gave the exact value in 10 and 7 of 410 cases, compared with 8 for AQ. AQ retained the original-development lead. AV's paired rate was 0.25 percentage points below AU's, with a 95% family-bootstrap interval from −1.52 to +1.26. [Original and source-family execution counts](1b-sft-curriculum-comparisons.json)

### Training on tokens that exchange two program behaviors

AW repeated AU's 256 updates from AQ with the same programs and optimizer settings. A token-swap test on 5,120 training pairs identified 183 distinct pairs where exchanging one token also exchanged the programs' behavior on the tested inputs. Those pairs supplied 366 training positions. Step 64 won the four-checkpoint screen. [Training and checkpoint selection](1b-sft-curriculum-comparisons.json)

| Checkpoint | Original individual /792 | Both requirements /396 | Families /22 | Signature /55 | Instruction /55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AQ, step 24 | 295 | 113 | 9 | 32 | 39 |
| AU, step 64 | 213 | 75 | 6 | 34 | 43 |
| AW, step 64 | 220 | 78 | 6 | 36 | 41 |

AW gained three paired passes over AU, a difference of +0.76 percentage points with a 95% family-bootstrap interval from −0.51 to +2.53. On the 41 held source pairs at two indentation endpoints, both models chose both correct tokens in 55/82 trials given the common prefix and wrote both complete programs in 28/82 trials. AQ retained the original-development lead. [Source checks and paired outcomes](1b-sft-curriculum-comparisons.json)

### A size comparison on the same original requirements

The December 12 comparison tested AQ against DeepSeek-Coder-1.3B-Instruct on Q’s previously opened 20 original families. AQ has 1.096 billion parameters and used its native BF16 weights. DeepSeek has 1.346 billion parameters and ran in Q8_0 with the released tokenizer. All inference for this comparison ran locally on CPU. On four newly written elementary functions, DeepSeek passed none with a repetition penalty of 1.2 and all four with 1.0, under both direct completion and its released instruction template. The original-family comparison ran under both settings. [Upstream model and tokenizer](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct/tree/e063262dac8366fc1f28a4da0ff3c50ea66259ca) · [Quantized weights](https://huggingface.co/TheBloke/deepseek-coder-1.3b-instruct-GGUF/tree/4595af8c3dff738094bd6c86054dfb5a90d5c41e) · [Execution controls](1b-sft-language-followup.json)

The table uses the same 120 four-space function prefixes, one greedy completion apiece and the same execution tests. Each pair asks for two different behaviors under the same signature. The four separately archived AQ answers used to check the CPU decoder matched the original GPU output exactly. [Matched four-space results](1b-sft-language-followup.json)

| Model | Repetition penalty | Individual /120 | Both rules /60 | Families with a pair /20 |
| --- | ---: | ---: | ---: | ---: |
| AQ, step 24 | 1.2 | 15 | 0 | 0 |
| AQ, step 24 | 1.0 | 14 | 0 | 0 |
| DeepSeek-Coder-1.3B-Instruct | 1.2 | 0 | 0 | 0 |
| DeepSeek-Coder-1.3B-Instruct | 1.0 | 46 | 15 | 7 |

Across both indentation boundaries, DeepSeek with penalty 1.0 passed 95/240 individual prompts and 32/120 pairs across eight families in direct completion. Applying a second cap of 256 project tokens gave the same counts. These runs demonstrate that a model within roughly 23% of WSM’s parameter count can satisfy both requirements in several of the original families. The models differ in pretraining, SFT and numerical precision. [Native and project-token budgets](1b-sft-language-followup.json)

Using DeepSeek’s released chat template on the same two indentation boundaries, executing the complete reply as Python gave 36/240 individual passes and 15/120 paired passes. Reading the first complete Python code block in each reply gave 61/240 and 19/120. Both counts held under the second token cap. All 960 external replies and 240 AQ completions from the two penalty settings were re-executed locally. [Scores by decoder, response format and token budget](1b-sft-language-followup.json)

The December 14 comparison ran the native project checkpoints on GPU with both indentation boundaries and the same greedy settings at penalty 1.0. Base, Q and AQ passed 0/240, 18/240 and 29/240 prompts, with 0/120, 0/120 and 1/120 paired passes. AQ’s four-space GPU subset passed 15/120 prompts and 1/60 pairs. The earlier CPU subset passed 14/120 and 0/60. All 720 stored project answers were re-executed on CPU. [Native checkpoint results](1b-sft-language-followup.json)

### Multivariate comparisons and a matched restart from Base

AX updated the token that distinguishes two tested comparison operations in functions of at least two arguments. Its selected step 64 solved 78/396 original development pairs, compared with 75/396 for its matched AU control and 113/396 for AQ. On held source programs where the extra token loss applied, AX and AU both picked the correct token given the true prefix in 90/96 trials and wrote 19/96 and 20/96 complete solutions. [Matched branch results](1b-sft-curriculum-comparisons.json)

AY started from the unedited merged Base and AZ started from AQ. Each arm saw the same 50,331,648 input tokens in the same order over 1,536 updates, with an identical answer mask and optimizer settings. Both arms advanced step 512 from screening.

| Checkpoint | Original prompts /792 | Both rules /396 | Families /22 |
| --- | ---: | ---: | ---: |
| AQ, step 24 | 295 | 113 | 9 |
| AY, step 512 | 218 | 72 | 5 |
| AZ, step 512 | 255 | 90 | 7 |

AZ scored 4.55 percentage points above AY on paired requirements. The 95% family-bootstrap interval ran from −10.86 to +20.71. AQ retained its development lead. On 148 source programs with two independent wordings, AQ, AY and AZ solved both wordings for 65, 36 and 62 programs respectively. Earlier SFT had already covered the implementation for 134 of these programs. [Matched initialization and source-program results](1b-sft-curriculum-comparisons.json)

### Training with the original descriptions of the same programs

BB and BC ran 192 updates from AQ with identical target code tokens and loss weights in each block. BB saw a bare signature. BC saw the signature and the source’s documented request. Both selected step 64. They passed 263/792 original development prompts each and 88/396 and 89/396 pairs. The paired difference was +0.25 percentage points, with a 95% family-bootstrap interval of −0.76 to +1.52. AQ stayed ahead at 113/396 pairs. [Training and development results](1b-sft-curriculum-comparisons.json)

In a separate execution test on 128 held source programs with neutral function names, AQ, BB and BC passed 49, 52 and 52 programs with their real descriptions and 5, 6 and 7 from bare signatures. Real descriptions helped all three models on those source programs. Training with the descriptions did not improve performance on the original development families in this comparison. [Held source programs](1b-sft-curriculum-comparisons.json)

### Recognizing a correct program and generating one

On the previously opened 20 original families, AQ repeated Q’s eight-draw diagnostic and then used 32 draws with the same sampler. Execution tests found a correct answer for 69/240 prompts in eight draws, 88/240 in sixteen, and 98/240 in thirty-two. Both requirements had a correct candidate in 14/120, 19/120 and 23/120 pairs, allowing a different draw for each. Requiring both in the same draw gave 9/120, 10/120 and 14/120. Choosing by the model’s average likelihood from the greedy answer and eight sampled answers passed 29/240 prompts and 2/120 pairs.

With two correct reference programs supplied, Base, Q and AQ separately preferred the correct program for both wordings in 37/120, 78/120 and 80/120 pairs. The formal three-seed AQ generation result on this cohort was 85/720 individual and 2/360 paired passes. [Candidate and reference-choice diagnostics](1b-sft-language-followup.json)

### Earlier checkpoints and transfer across wordings

The replay from AO covered the first 24 AQ updates with the original 96-step learning-rate schedule. Steps 8, 12, 16 and 20 passed 36, 37, 36 and 39 of 132 greedy development pairs. The step-24 tensors differed from the original AQ run. The replay’s step 20 and the original AQ step 24 tied at 113/396 pairs and nine families in the three-seed comparison. AQ passed 295 individual prompts to the replay’s 292. [Replay and execution recount](1b-sft-curriculum-comparisons.json)

BE and BF trained from AQ on 4,096 pairs of short programming requests, plus 12,288 matched rehearsal examples. BE combined filtering and mapping in one list comprehension. BF stored the selected items in a separate variable. BG used BF’s exact code targets, order and loss weights with more varied English requests. All three trained for 128 updates. The evaluation paired new combinations from the same generator with rewritten descriptions, keeping each signature and execution test fixed.

| Model | Original development /396 | Held combinations /128 | Second sample, original wording /32 | Same sample, rewritten /32 |
| --- | ---: | ---: | ---: | ---: |
| AQ | 113 | 23 | 4 | 1 |
| BF | 79 | 124 | 32 | 1 |
| BG | 45 | 124 | 32 | 2 |

Every cell counts pairs in which both programs passed. The original development column uses three seeds and two indentation boundaries. The other columns use one greedy completion from four spaces. A first 32-pair rewriting check motivated BG. The second sample included eight additional pairs per input type, excluding the first 32. Selection and rewriting took place after BG’s recipe was fixed and before scoring. Only the descriptions changed. Both samples share the training generator’s operations. A false pass on output ordering prompted a recheck of the stored completions with 17 inputs added to the original 10 for every model. This changed AQ’s full combination score from 24 to 23 pairs. [Original and strengthened tests, both samples and uncertainty](1b-sft-curriculum-comparisons.json)

### Eight checkpoints on a fresh set of 20 original families

The December 11 plan fixed five checkpoints for the AH comparison and three additional controls (Base, AO and AQ) under one protocol. The 20 families were sealed on December 14 at 14:47 local time. It contained five families each for integers, integer pairs, words and labeled amounts. Each family contributed three parameter settings, two indentation boundaries and three seeds. A paired pass required both behaviors under the same signature for that setting, indentation and seed. All eight checkpoints cleared the relevant training-overlap checks, and all 5,760 generated answers were re-executed. [Per-seed counts and uncertainty](1b-sft-language-followup.json)

| Checkpoint | Individual /720 | Both rules /360 | Families with a paired pass /20 |
| --- | ---: | ---: | ---: |
| Merged Base | 0 | 0 | 0 |
| mix42 | 6 | 1 | 1 |
| A, step 1,050 | 13 | 0 | 0 |
| I, step 576 | 60 | 5 | 2 |
| Q, step 384 | 78 | 17 | 2 |
| AH, step 32 | 89 | 14 | 2 |
| AO, step 72 | 69 | 4 | 1 |
| AQ, step 24 | 73 | 3 | 1 |

Q’s 17 paired passes came from two families, contributing 11 and six. AQ’s three came from one family. AQ trailed Q by 3.89 percentage points on pairs, with a 95% family-bootstrap interval from −10.83 to 0. On the earlier set of 20 original families, both had 2/360. These two comparisons give little evidence for a general advantage from AQ’s higher development score. [New cohort and earlier comparisons](1b-sft-language-followup.json)

### OpenCoder data selection and partial updates

The selection pipeline screened the 118,278 Python tasks in OpenCoder’s Educational-Instruct subset. Of 22,961 candidate functions, 14,889 survived the initial execution, deduplication and overlap checks. The local checks used literal source fixtures and an isolated interpreter. The filter also screened known training structures and benchmark matches. Equivalent implementations and pretraining exposure can remain. [Pinned OpenCoder subset](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2/tree/7d28f40d579edd7c24402d17d0c7639f991e6f8d/educational_instruct) · [OpenCoder paper](https://arxiv.org/abs/2411.04905)

The holdout contained 128 pairs of tasks with identical signatures after renaming the functions. Each reference had to pass its own assertions and fail the other task’s assertions. The set contains 64 integer-list pairs, 54 word-list pairs and ten pairs using lists of integer pairs. It has no labeled-record pairs. Of the 256 tasks, 244 have three source tests each and 12 have four. A pass establishes agreement with those tests. Both indentation boundaries use greedy decoding with a 256-token cap.

BH and BI used the same starting weights, 96 updates and 3,145,728 input tokens each. The matching procedure grouped exercises in threes by input category, arity and tokenized answer length. The code version of Instruction-Following Difficulty divides AQ’s average loss on the answer with the request and a neutral signature by its loss on the same answer given just the signature. Matching excluded ratios above one. BH picked randomly within each group. BI took the largest remaining ratio. The two groups shared 490 of 1,536 programs. [IFD method](https://aclanthology.org/2024.naacl-long.421/) · [Study of selection baselines](https://arxiv.org/abs/2503.01807)

An early data check caught unstable ordering when a program sorted a set of strings by length. Checks in six separate interpreters covered the held programs and at-risk training functions. The final screen excluded 197 training candidates that combined sets with ordered outputs. The final check reran every newly packed solution in both indentation formats before fine-tuning. All 6,144 passed.

BJ used BH’s exact data with 547,923,968 trainable parameters. Because this model fuses its query, key and value projections, the BJ run froze ten fused matrices and ten output projections in complementary blocks. The mask also froze the input embedding, one norm in each block and half the feed-forward matrices. All 71 frozen tensors matched their initial bytes and the other 72 tensors changed. [Half Fine-Tuning](https://aclanthology.org/2025.acl-long.626/)

The exact matching procedure left only 141 single-argument integer-list programs per arm and no single-argument examples of the other three list categories. The exploratory BK run replaced 571 exercises while keeping answer lengths and rehearsal examples fixed. BL used BH’s identical inputs with no loss on OpenCoder answers. Independent attention boundaries separated the new exercises from historical replay.

| Model | Development pairs /396 | Families /22 | OpenCoder individual /512 | OpenCoder pairs /256 | Pairs correct at both indentations /128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AQ, step 24 | 113 | 9 | 120 | 12 | 3 |
| BH, random within length and type | 93 | 8 | 118 | 10 | 2 |
| BI, difficulty selection | 90 | 8 | 115 | 12 | 3 |
| BJ, partial updates | 96 | 7 | 122 | 11 | 3 |
| BK, wider list coverage | 91 | 9 | 120 | 14 | 3 |
| BL, rehearsal only | 90 | 6 | 123 | 12 | 2 |

Each new arm used a single training seed. Development used three generation seeds, and the held source test used greedy decoding. AQ retained the development lead. BK gained two paired passes over AQ on the new source set, a difference of +0.78 percentage points with a 95% paired bootstrap interval from −1.17 to +3.13. Rehearsal alone also reduced original development performance. Restoring the OpenCoder supervision moved the score from 90 to 93 pairs. [Selections, execution counts and confidence intervals](1b-sft-curriculum-comparisons.json)

### OpenCoder follow-up on another 20 original families

A different cohort of 20 original families was sealed at 21:50 local time on December 14. All five new training runs were already complete. The last development decision was locked at 21:53. The supplemental comparison was registered before any answers on this set were generated. The original five checkpoints ran first. AQ and the five supplemental checkpoints cleared the behavioral overlap checks. All 7,920 answers were re-executed. [Cohort and matched results](1b-sft-language-followup.json)

| Checkpoint | Individual /720 | Both requirements /360 | Families with a pair /20 |
| --- | ---: | ---: | ---: |
| mix42 | 0 | 0 | 0 |
| A, step 1,050 | 2 | 0 | 0 |
| I, step 576 | 59 | 7 | 1 |
| AH, step 32 | 49 | 6 | 2 |
| AO, step 72 | 23 | 1 | 1 |
| AQ, step 24 | 30 | 1 | 1 |
| BH, random within strata | 27 | 0 | 0 |
| BI, difficulty selection | 30 | 0 | 0 |
| BJ, partial updates | 31 | 1 | 1 |
| BK, wider list coverage | 31 | 1 | 1 |
| BL, rehearsal only | 32 | 3 | 1 |

Compared with AQ, BJ gained 18 individual passes and lost 17. BK gained 15 and lost 14. All three of BL’s paired passes came from one family. The earlier I checkpoint had the highest paired count on this set, also concentrated in a single family. No new arm improved paired coverage across families.
