# What changed with the 1B base and its pretraining held fixed?

On December 15–16, 2026, we tested 38 more post-training runs. I set the goal of improving accuracy on new Python tasks while keeping the 1,095,845,888 parameters and the original 30,977,679,360-token pretraining run fixed. I asked AI assistants to choose and run the comparisons, verify the training examples and check the scores. Each run used gradient-based learning on a separate copy. The released weights and source training data stayed intact.

CN reached 35/55 on the project tasks and 31/164 on HumanEval, giving 66/219. The same checkpoint passed both requirements in just 4 of 360 trials on 20 new families. The two results measure different aspects of writing code from a specification.

[All 38 development runs](1b-31b-development.csv) · [Independent assessment](1b-31b-sealed.csv) · [Public tests by checkpoint](1b-31b-checkpoints.csv) · [Recounts and evidence](1b-31b-verified.json) · [Project history](README.md)

## December 15 · How far did the previous winner transfer?

The next 20 original families were ready on December 15. They had been reserved for the earlier AQ decision. Each model generated two implementations under the same signature at three parameter values, two indentation boundaries and three sampling seeds. A pair counts only when both pass the same trial. The 360 pairs come from 20 families, so related attempts can succeed or fail together.

| Checkpoint | Individual /720 | Both /360 | Families with a pair /20 |
| --- | ---: | ---: | ---: |
| mix42 | 7 | 0 | 0 |
| A, step 1,050 | 18 | 0 | 0 |
| I, step 576 | 58 | 1 | 1 |
| AO, step 72 | 51 | 1 | 1 |
| AQ, step 24 | 56 | 2 | 2 |

I also scored two supplied reference programs under each requirement. AQ gave the correct program the higher mean token log probability for both requirements in 86 of 120 comparisons. This diagnostic already supplies the solutions. It does not measure the model's ability to write them.

## December 15 · Earlier checkpoints and new instruction sources

Using the original 22 development families, the first question was whether I had kept tuning an already specialized checkpoint. On the same [OpenCoder educational](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2) training stream, starting at Q, AH and AQ gave 94, 93 and 93 paired passes respectively, below the starting scores of 102, 102 and 113.

Two 64-step runs from Q each used 1,024 new tested functions with earlier examples for rehearsal. The [KodCode](https://huggingface.co/datasets/KodCode/KodCode-V1) run gave 84 pairs. The [APPS](https://huggingface.co/datasets/codeparrot/apps) and [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) mixture gave 88. Low-rank adaptation on the latter stream gave 83. It trained 5,406,720 low-rank parameters and used its own learning rate. The frozen parent tensors matched bit for bit after training, and exporting the effective weights preserved the checked logits.

A subsequent audit of the mixture found a dictionary-key intersection whose written specification allowed any ordering. Its exact list test failed intermittently across processes. A separate test confirmed the required list type, membership, case and multiplicities on the ten provided inputs and 64 additional ones. I preserved the original measurements and screened out order-sensitive cases for the larger runs.

## December 15–16 · Execution feedback and preference learning

Eight completions per training prompt let me ask whether the model was already sampling a working answer. In the first run, 784 of 1,280 training prompts had eight failures. I repeated the experiment with partial credit for exact matches on individual inputs, requiring at least two different correct outputs. All development scores still require every test to pass.

| Start | Reward used for training | Training prompts with varying rewards /1,280 | Development pairs /396 | Coverage /22 |
| --- | --- | ---: | ---: | ---: |
| Q | Full solution only | 459 | 102 | 8 |
| Q | Partial credit | 1,028 | 104 | 7 |
| AQ | Full solution only | 458 | 111 | 9 |
| AQ | Partial credit | 1,023 | 111 | 8 |

The group updates used a [leave-one-out baseline](https://arxiv.org/abs/2402.14740) and constrained the change from a frozen parent on sampled prefixes. With the same prompts and Q as the start, a fourfold increase in peak learning rate yielded 104 additional fully passing training completions, yet the development score went from 102 pairs to 94. The two Q reward rules differed by two development pairs. A paired bootstrap over families gave a 95% interval of −1.01 to +2.27 percentage points.

I separately formed 512 training pairs of correct and incorrect solutions from these trajectories. For 196 pairs, the small model had generated the passing solution. The remaining positives used a verified training reference. Learning from the positives and adding a [preference objective](https://arxiv.org/abs/2305.18290) gave 84 pairs each. Each model solved six pairs that the other missed.

## December 16 · Which data should keep receiving gradients?

On 384 pairs built from [TinyPython](https://huggingface.co/datasets/BertilBraun/TinyPython), I checked two independently generated implementations and required the wrong rule's program to fail. Uniform answer supervision gave 103 development pairs. Giving more weight to the positions where the two answers diverged gave 100, with the same total answer weight and the same input tokens.

I also split the gradients in the earlier APPS and OpenCodeInstruct mixture. Learning only from the new programs gave 83 pairs. Rehearsal alone gave 88. Training on both gave 88, though these two tied runs each passed 19 pairs missed by the other. Learning the new programs while matching the frozen parent's token distributions at rehearsal positions gave 90.

## December 16 · More data and a new start from Base

The source audit compared 11,694 public instruction candidates with independently proposed tests from a local teacher that only saw each request and signature. Of those, 5,509 produced usable literal fixtures, and 1,869 passed execution and overlap checks. Failure can reflect ambiguity or an incorrect test as well as an incorrect program. I removed repeated tasks before constructing training streams. All 111,182 distinct whitespace-normalized instructions in the OpenCoder Evol release already occurred in [Magicoder-Evol](https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K). I found 92,474 shared instructions in the 156,526-row [CodeFeedback](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) file and the two Magicoder sources.

The 5,056-task public mixture included [BigCode Self-OSS](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k), [Magicoder-OSS](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K), [UltraInteract](https://huggingface.co/datasets/openbmb/UltraInteract_sft), [OpenCoder user requests](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage1), [OpenCodeGeneticInstruct](https://huggingface.co/datasets/nvidia/OpenCodeGeneticInstruct) and other sources. The individual sources varied widely in size. Only one directly extracted TACO task remained after filtering. Learning the mixed tasks from AQ gave 86 development pairs. Adding older examples gave 92. The latter gained eight pairs and lost two, concentrated in just two families.

A separate 3,072-task mixture of KodCode, [CodeFuse Python exercises](https://huggingface.co/datasets/codefuse-ai/CodeExercise-Python-27k) and [CodeFuse Evol](https://huggingface.co/datasets/codefuse-ai/Evol-instruction-66k) scored 79. All arms using sources marked for noncommercial use remained separate local research runs. No weights or dataset copies from those runs are provided here.

The wider OpenCodeInstruct audit covered all 5,000,000 training records. I used a structure-based holdout, removed duplicates across shards and checked both original and neutral function names in independent interpreters. The final 20,768 functions supplied 41,536 presentations with 2,897,879 supervised target tokens. The direct Base run reached 34/396 pairs from 4/396, while the Q continuation dropped from 102 to 82. The learning rates differed between these recipes.

| Training from the unedited merged Base | Paired /396 | Individual /792 | Coverage /22 | Project signatures /55 |
| --- | ---: | ---: | ---: | ---: |
| Before SFT | 4 | 25 | 1 | 9 |
| 20,768 screened public functions | 34 | 130 | 5 | 33 |
| Public mixture, then earlier I and Q examples | 73 | 248 | 6 | 32 |
| The same 1,118 updates in shuffled order | 93 | 273 | 6 | 34 |

The last two runs used identical token blocks, weights, seed and learning-rate schedule. I preserved both members of each training pair in the same update. Shuffling gained 25 development pairs and lost five, with a paired family interval of 0 to +11.36 percentage points. Both runs covered six families.

Finally I compared three sets of answers to 944 identical training requests. Source solutions scored 92 development pairs, verified local teacher solutions scored 94, and adding a short explanatory comment scored 86. Answer length changed how many rehearsal examples fit in each run.

## Did selecting one of eight solutions help?

This additional test used a single group of eight candidates per prompt, with 132 pairs. The scoring head learned from execution on training tasks. It only received a single requirement and the generated code at evaluation time. Its decision was saved before running the evaluation tests. I subsequently tried a separate exploratory vote over program outputs on 32 generic unlabeled inputs.

| Method | AQ individual /264 | AQ pairs /132 | BP individual /264 | BP pairs /132 |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 100 | 39 | 100 | 35 |
| Mean token likelihood | 94 | 29 | 97 | 30 |
| Learned scoring head | 101 | 30 | 104 | 31 |
| Unlabeled behavior vote | 99 | 37 | 100 | 29 |
| Best possible after reading test outcomes | 135 | 49 | 137 | 53 |

The last row measures the available solutions in these samples. A real selector cannot see those answers. Neither scoring method improved on greedy paired execution. I kept the additional-budget results separate from the official three-seed scores.

Across the first 28 runs, CN and CR tied at 111 development pairs, behind AQ at 113. These comparisons use the same development families repeatedly. The reported intervals resample complete families and do not correct for trying multiple recipes. They cannot establish an architectural ceiling.

[First 28 runs in training order](1b-31b-first28.csv) · [Screening, data sources and early measurements](1b-31b-first28.json)

## December 16 · Two instructions under one function signature

Most public instructions describe only one behavior. To practice switching between requirements, we used two local models to write and independently solve training problems. Qwen3.6-35B-A3B wrote both the assignments and the programs for new scenarios. It also described pairs of existing programs adapted from checked public functions. Qwen3.8-27B saw the requirements and signature, without the original solutions. The two models belong to the same family and may share mistakes.

Including two pilots, 18,949 authoring requests yielded 6,100 pairs ready for the second model. Of these, 3,024 passed the first checks for agreement and duplicates. We kept entire settings aside, screened across batches and tested whether interchanging the two programs caused each to fail. That left 2,054 pairs. We used 2,048 in complete batches. Each of the two requirements appeared once at each indentation boundary.

An extra audit after enrollment added 64 inputs to every pair. Both implementations agreed on all extra inputs for 2,043 pairs. Five had disagreements, including how to handle mixed case and when a repeated label qualifies. Those five stayed in the registered comparison. An agreement rate cannot tell us how often both programs share a mistake.

| Run | What changed | Paired /396 | Individual /792 | Coverage /22 |
| --- | --- | ---: | ---: | ---: |
| AQ, step 24 | Existing selection | 113 | 295 | 9 |
| CG | Reuse the same implementation | 78 | 237 | 9 |
| CH | Use the second solution on pass two | 74 | 234 | 9 |
| CO | Give execution credit per requirement | 111 | 295 | 8 |
| CP | Also reward the pair and the inputs that distinguish it | 110 | 294 | 9 |
| CS | Cross two values with two requirements | 93 | 298 | 10 |
| CT | Also favor the correct token at the changed number | 94 | 300 | 10 |
| CU | From Base, replace 158 of CB’s 1,118 updates with paired data and review | 81 | 254 | 8 |
| CV | Learn the full answer on problems with a verified local mistake | 91 | 255 | 9 |
| CW | Give that individual choice more weight | 100 | 273 | 9 |
| CY | Learn from a verified teacher on the student’s own prefixes | 89 | 252 | 7 |

CG produced no syntax errors in 792 original development answers, down from six for AQ. Its assertion failures rose from 428 to 506. Changing the implementation on the second pass changed 3,979 of 4,096 code strings. CH gained eight pairs and lost twelve relative to CG. Answer lengths changed the number of review examples that fit in each block.

CO and CP each used 18,432 student samples on 2,304 training requirements. CO gave partial credit only when at least two distinct expected outputs were correct. CP put more weight on inputs where the requested behaviors differed and on success of the paired draw. The first batch of samples was identical. There were 1,485 requirements for CO and 1,479 for CP with no complete solution in eight draws.

## December 16 · Why did single and paired scores diverge?

For CS and CT we changed a number in both an instruction and its solution, requiring a single token change in each. The altered descriptions were solved again independently. We obtained 388 contrasts from 211 source pairs, with 3,104 verified training positions. CT’s extra loss favored the correct number over the competing one. It gained two development pairs and lost one relative to CS.

Compared with AQ, CT gained 67 individual answers and lost 62. The number of trials with exactly one correct requirement rose from 69 to 112. The number with both correct fell from 113 to 94. CT set a new individual high of 300 out of 792, one more than the earlier AE. Both new runs covered ten families. The original decision still prioritized passing both requirements.

For CU we went back to the merged Base, keeping the same update permutation as CB. We matched all inputs and weights in 30,720 unchanged blocks, replacing 5,056 other blocks. CU gained twelve development pairs and lost 24 relative to CB. Its coverage rose from six families to eight.

## December 16 · Learning from a consequential token

On the correct prefixes of 4,095 training solutions, we tried replacing one token with a high-ranked alternative from AQ. We retained a replacement only if the changed program ran, passed at least one input, failed another and passed the overlap checks. We found 2,706 such training requirements. For 1,275 of them, the incorrect token was AQ’s first choice at that position.

CV and CW started from AQ and saw the same 4,096 presentations. Both included a penalty for moving away from the original predictions. CW also emphasized the distinguishing token. It gained 20 pairs and lost 11 relative to CV. The 95% interval for the difference was −2.53 to +8.33 percentage points. CW still passed 13 fewer pairs than AQ.

## December 16 · Which model can teach the student?

We first tested whether showing AQ a worked example gave it a stronger training signal. On 256 training requests, AQ solved 48 alone, 67 with the correct example and 75 with an example for the other requirement. The correct example needed to beat both controls by at least 26. We dropped that approach before training.

We then tested AQ, CG and CH on 2,298 requirements from the training pool, with no examples in the prompts. CG solved 493, compared with 352 for AQ. It solved 260 that AQ missed, including 92 that had failed in all 16 earlier samples from CO and CP. It also lost 119 of AQ’s successes. CH solved 445. Both teachers met the predeclared thresholds. We chose CG for the larger number of previously unsolved cases.

For CY we used [on-policy distillation](https://arxiv.org/abs/2306.13649). Every step paired 64 prompts that CG had solved and AQ had missed with 64 that AQ had already solved. The student sampled the code. At those prefixes the frozen CG supplied the target distribution for the former group, and AQ supplied it for the latter. CY gained four development pairs and lost 28 relative to AQ. Having a verified solution for a prompt did not ensure useful guidance once the student chose a different prefix.

## Locked results

We selected by paired passes on development, then the number of families with at least one correct pair, individual passes and the sum of the two project checks. The 38 trials comprised 35 research runs and three local noncommercial runs. CN, CO and CR all scored 111 pairs. CN covered nine families and the others covered eight. CD led the noncommercial branch. AQ retained the overall lead. Only the two locked new leaders received new HumanEval scores.

| Checkpoint | New individual /720 | New paired /360 | Coverage /20 | Project /55 | HumanEval /164 | Sum /219 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mix42 | 7 | 0 | 0 | 31 | 0 | 31 |
| Q, step 384 | 20 | 0 | 0 | 36 | 27 | 63 |
| AH, step 32 | 29 | 3 | 1 | 30 | 26 | 56 |
| AQ, step 24 | 43 | 4 | 2 | 32 | 28 | 60 |
| CN, step 80 | 36 | 4 | 2 | 35 | 31 | 66 |
| CD, step 64 | 22 | 0 | 0 | 35 | 28 | 63 |

The 20 families in this table were separate from all earlier panels. CN gained two complete pairs and lost two relative to AQ. With 24,000 paired resamples of whole families, the 95% interval for the difference was −0.83 to +0.83 percentage points. Both had 86/120 comparisons where they preferred the correct reference program for each requirement when both solutions were supplied.

CN improved on AQ by three project attempts and three HumanEval tasks, without losing any earlier passes in those two columns. All three new HumanEval wins and zero losses give an exploratory two-sided exact McNemar p-value of 0.25. The small count of changed tasks limits what we can conclude. CN’s 41/55 on the full English project instructions and 34/164 with four trailing spaces on HumanEval are separate controls. [Matched gains and losses](1b-31b-public-changes.json)

The original scorer expected the older B weights at a path that had been archived. The run stopped before any new public response was generated. We verified the historical B archive receipt and earlier evaluations, with no fresh access to that binary. We checked both current models against their frozen hashes, verified the HumanEval file digest and matched all 328 presentations to AQ’s existing prompt, entry point, order, indentation and seed. We used the original decoder and execution worker. A separate replay of all 4,320 new original attempts and 656 public attempts gave the same verdicts on every one.

## What could an ideal selector recover?

We aligned 76,824 recorded answers from 97 different development checkpoints and independently reran 11,967 distinct program-and-test combinations. No verdict changed. With the answers to every test known in advance, choosing a different checkpoint for each pair could recover 183/396 pairs in 14/22 families. Choosing separately for each individual request could recover 549/792 answers. These numbers describe the existing samples. A real selector cannot observe test outcomes and a new training method could produce different answers.

The 38 student training jobs took a combined 5 hours 32 minutes 49 seconds, checkpoint compaction 11 minutes 24 seconds and full development scoring 4 hours 36 minutes 5 seconds. These intervals exclude collection, teacher inference, data verification, independent evaluation and supplemental inference. The 246,775,808 student training positions include padding and use different objectives. We retained one full-precision endpoint per run, totaling 155.13 GiB.

## Transfer within a training source

We ran three additional checks after the checkpoint decision. They answer different questions, so their scores stay separate from the public sum and from the original-family assessments.

- **Held public functions.** After excluding matching program structures, names, requests and known behaviors, 222 problems remained. We generated at both indentation boundaries. Q and CN each passed 104/444, AQ passed 96 and mix42 passed 27. These tasks may still have related algorithms in the training data.
- **Held education problems.** On 575 prompts outside the training split for the reward and preference experiments, Q passed 114, BP passed 116, BQ passed 98, BR passed 97 and CC passed 114. Each prompt used one preassigned indentation. The split applies to those experiments only.
- **New settings within the same generator.** We held out whole scenario types before writing paired training problems. On 139 eligible pairs with both indentation boundaries, CG passed 91/556 individually and 25/278 in pairs, compared with 65 and 18 for AQ. CG did better here even though it lost 35 pairs on the original development set. Its benefit depended on where the problems came from.

In a subset of 29 held scenarios, we could also change a number, check both implementations and get an independent solution to the new wording. This gave two requirements at two numbers and two indentation boundaries. For the matched number trials CS and CT, nine of the 232 generated answers differed, with no change in pass or fail status. Both trials passed 35/232, including 15/116 comparisons where the program was correct at both values. CU passed 63/232 and 29/116, respectively. This is a small, highly selected subset.

## Extra inference on the same 20 families

We fixed the same two checkpoints and repeated the candidate-ranking check on 240 requests, using the two indentation boundaries. The selectors had no access to expected outputs. Behavior voting used generic inputs without answers. Each extra-budget method had eight candidates per request. Only the last row requires seeing the evaluation outcomes.

| Selection | AQ individual /240 | AQ paired /120 | CN individual /240 | CN paired /120 |
| --- | ---: | ---: | ---: | ---: |
| First greedy completion | 9 | 0 | 10 | 0 |
| First stochastic completion | 16 | 1 | 14 | 0 |
| Highest mean token log probability | 28 | 5 | 25 | 4 |
| Learned scoring head | 28 | 3 | 24 | 4 |
| Unlabeled behavior vote | 22 | 4 | 20 | 5 |
| Any success among eight, after scoring | 47 | 8 | 55 | 11 |

Ranking by token probability gave AQ and CN their paired passes in only one family each. For the development prompts, this same strategy reduced AQ’s paired score from 39 to 29 and CN’s from 38 to 31 out of 132. Each independent check needs to keep its own baseline.

In a separate experiment we varied the repetition penalty, contrasted a full request with the bare signature and prepended retrieved training examples. None of the alternatives matched ordinary greedy decoding on paired development accuracy. Averaging AQ and Q token scores at inference gave 10/240 individual passes and 1/120 paired. AQ alone gave 10 and 0, respectively. Generating those 240 outputs took 33.89 seconds with both models and 17.03 with AQ alone, excluding loading and tests.

We also reran AQ’s greedy control at batch sizes 32 and 64. Of 264 completions, 13 differed and one changed pass status, giving 101 and 100 individual passes respectively. With the batch size fixed, rerunning and changing only the sampling wrapper each produced identical text. The official scores used one-at-a-time generation. [Supplemental counts and inference settings](1b-31b-diagnostics.json)

## Did CT’s individual score transfer?

After seeing the individual development high, we registered a second assessment. We fixed the six checkpoints for this confirmation before opening either of the two panels. Our main comparison here was CT against AQ on individual answers. We used the same 720 generations and 360 paired trials per model, on 20 different families. Eleven came from an unexposed part of the earlier reserve. Nine came from 1,584 new proposals. We excluded the first panel’s entire candidate pool, including spares, by behavioral fingerprints.

| Checkpoint | Individual /720 | Both /360 | Families with a pair /20 |
| --- | ---: | ---: | ---: |
| mix42 | 3 | 0 | 0 |
| Q, step 384 | 39 | 2 | 1 |
| AQ, step 24 | 35 | 1 | 1 |
| CN, step 80 | 32 | 0 | 0 |
| CS, step 97 | 28 | 2 | 1 |
| CT, step 97 | 26 | 2 | 1 |

CT gained seven individual passes and lost sixteen relative to AQ. The difference was −1.25 percentage points. A 95% interval from 24,000 paired resamples of whole families ran from −4.31 to +1.25 points. CT and CS each solved two pairs in a single family. CT’s individual gain on development did not carry over here. All 4,320 generated answers were rechecked through 2,493 distinct executions with no change in verdict. [Second panel and matched changes](1b-31b-individual-confirmation.json)

On each panel only two of the 20 families had even one fully successful pair from any of its six checkpoints. If we knew all outcomes and could choose a different checkpoint for every pair, the available generations would give nine pairs on the first panel and five on the second. The two sets and their checkpoint lists differ, so we keep these results separate.

## Repeating the candidate selection check

After the first panel and before any model saw the second, we registered a repeat of all eight-candidate comparisons. The two models and scoring heads stayed fixed. Each model supplied 1,920 candidates for 240 requests, after the ordinary results had been verified.

| Selection | AQ individual /240 | AQ paired /120 | CN individual /240 | CN paired /120 |
| --- | ---: | ---: | ---: | ---: |
| First greedy completion | 12 | 1 | 12 | 1 |
| First stochastic completion | 10 | 0 | 10 | 0 |
| Highest mean token log probability | 18 | 1 | 16 | 2 |
| Learned scoring head | 19 | 2 | 17 | 2 |
| Unlabeled behavior vote | 19 | 4 | 15 | 2 |
| Any success among eight, after scoring | 33 | 6 | 34 | 7 |

The likelihood and learned selectors improved individual counts over greedy on both new panels. The gains were smaller on the second panel. All their paired successes there came from one family per model. Even with the test outcomes known, the eight candidates could only supply a correct pair in two families per model. [Repeated inference results](1b-31b-repeated-ranking.json)
