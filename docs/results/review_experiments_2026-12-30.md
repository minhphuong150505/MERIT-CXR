# Reviewer-response experiments, 2026-12-20 to 2026-12-28

This report collects every result from the GPU queue that ran on the training host from
2026-12-20 17:09 to 2026-12-28 01:19, plus the CPU re-analyses run on 2026-12-20 for the
reviewer response. The numbers were read from the score files on the host (paths at the end)
on 2026-12-30. No patient data is included.

Conventions:

- Stage 2: test n = 2,800 studies, beam 4 / length penalty 2, paper protocol (nltk tokenise,
  lowercase, pycocoevalcap; BERTScore = distilroberta-base, rescaled). CheXbert = `f1chexbert`,
  positive or uncertain counts as 1.
- Stage 1: test n = 3,269, argmax over the three classes (paper protocol, D-030).
- Paired study bootstrap, 2,000 resamples, 95% CI, unless "patient bootstrap" is stated.
- Stage-2 seed-noise bar (NB, 2026-10-26): BERTScore 0.0054, CheXbert micro F1-14 0.0192.
  A difference is only claimed when its CI excludes 0 AND it exceeds NB.
- One training seed per arm unless stated.

## 1. Stage-2 arms

| Arm | Stage 1 | Prompt | Cues | Train cues | LR | Seed | Val loss (epoch 2, kept) |
|---|---|---|---|---|---|---|---|
| A = PAPER (2026-12-01) | OFF | `paper` | Eq. 22 | predicted | 1e-4 | 16 | 1.03259 |
| B1 (new) | OFF | `paper_context` | Eq. 22 | predicted | 1e-4 | 16 | 0.97799 |
| B2 (new) | OFF | `paper_context` | cutpoints | `oracle_mix` | 1e-4 | 16 | 0.98164 |
| B = OFFCTX (2026-12-04) | OFF | `paper_context` | cutpoints | `oracle_mix` | 3e-4 | 16 | 0.94875 |
| B seed 17 (new) | OFF | `paper_context` | cutpoints | `oracle_mix` | 3e-4 | 17 | 0.94717 |
| C = MAIN (2026-11-30) | OFF + R1 | `paper_context` | cutpoints (R1) | `oracle_mix` | 3e-4 | 16 | 0.94892 |

So B1 = A plus the context lines only; B2 = B1 plus cutpoint cues and `oracle_mix`; B = B2 at
LR 3e-4. Queue entries B0 and B seed 18 were skipped (placeholder directories) and did not run.
All three new runs: 2 epochs, 2,800/2,800 reports written, 0 failures. Code: `210e416`.

### 1.1 Absolute test scores (beam)

| Arm | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | BERTScore | CheXbert micro F1-14 | macro F1-14 | micro F1-5 | macro F1-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.363 | 0.100 | 0.143 | 0.268 | 0.160 | 0.371 | 0.4931 | 0.3176 | 0.5429 | 0.4752 |
| B1 | 0.442 | 0.195 | 0.193 | 0.356 | 0.425 | 0.469 | 0.5530 | 0.4229 | 0.5842 | 0.5311 |
| B2 | 0.440 | 0.192 | 0.192 | 0.356 | 0.426 | 0.469 | 0.5665 | 0.4356 | 0.6088 | 0.5484 |
| B (s16) | 0.441 | 0.195 | 0.193 | 0.357 | 0.431 | 0.469 | 0.5562 | 0.4269 | 0.5986 | 0.5357 |
| B (s17) | 0.441 | 0.197 | 0.194 | 0.359 | 0.425 | 0.471 | 0.5637 | 0.4286 | 0.6033 | 0.5357 |
| C | 0.442 | 0.196 | 0.194 | 0.358 | 0.437 | 0.471 | 0.5645 | 0.4268 | 0.6069 | 0.5359 |

RadGraph F1 (original RadGraph, simple / partial / complete): A 0.229 / 0.204 / 0.156,
B1 0.334 / 0.309 / 0.254, B2 0.335 / 0.310 / 0.255, B 0.335 / 0.309 / 0.255,
B s17 0.338 / 0.311 / 0.257, C 0.338 / 0.312 / 0.257.

### 1.2 Splitting the Stage-2 bundle (B - A)

The 2026-12-04 OFFCTX run left the parts of B - A unseparated. B1 and B2 separate them.

| Difference | What changes | BERTScore | CheXbert micro F1-14 | RadGraph simple |
|---|---|---|---|---|
| B - A | everything | +0.0978 [+0.0923, +0.1039] | +0.0631 [+0.0522, +0.0744] | +0.1055 [+0.0992, +0.1120] |
| B1 - A | context lines only | **+0.0984 [+0.0926, +0.1040]** | **+0.0599 [+0.0477, +0.0714]** | +0.1047 [+0.0983, +0.1108] |
| B2 - B1 | cutpoint cues + `oracle_mix` | +0.0000 [-0.0030, +0.0030] | +0.0135 [+0.0053, +0.0220] | +0.0014 [-0.0021, +0.0050] |
| B - B2 | LR 1e-4 -> 3e-4 | +0.0006 [-0.0028, +0.0038] | -0.0103 [-0.0177, -0.0025] | -0.0006 [-0.0047, +0.0037] |

Other B2 - B1 differences: macro F1-14 +0.0127 [+0.0007, +0.0254], micro F1-5 +0.0246
[+0.0127, +0.0379]; every lexical metric crosses 0; 270 of 2,800 reports identical.

Reading:

- **Almost all of the Stage-2 gain over the paper's input comes from the context lines
  (indication + the previous study's FINDINGS).** B1 alone reaches B's BERTScore and 95% of its
  CheXbert gain.
- Cutpoint cues + `oracle_mix` add about +0.013 CheXbert micro F1-14. The CI excludes 0 but the
  gain is below the Stage-2 NB (0.0192), with one seed, so it is not claimed as a real effect.
- LR 3e-4 vs 1e-4 is within noise (-0.010 CheXbert, below NB).

### 1.3 Stage-2 seed noise at full budget (B seed 17 - B seed 16)

BERTScore +0.0017 [-0.0015, +0.0049], ROUGE-L +0.0023 [-0.0007, +0.0053], CIDEr -0.0060
[-0.0302, +0.0199], CheXbert micro F1-14 +0.0075 [-0.0000, +0.0152], macro F1-14 +0.0017,
RadGraph simple +0.0032 [-0.0010, +0.0071]; 190 of 2,800 reports identical.

This is the first full-budget Stage-2 seed pair. It is smaller than the pilot-budget NB
(0.0054 / 0.0192), so that NB stays a conservative bar. Note that MAIN - OFFCTX (R1's share,
2026-12-04: CheXbert micro F1-14 +0.0083) is about the size of this seed-to-seed difference
(+0.0075), which supports the existing verdict: **do not claim R1 improves the reports.**

## 2. Stage 1 OFF, three seeds

Same recipe as `run_20261024_nomv` (phase 1b + 1c), seeds 16 (the original run), 17 and 18.
Code `53b86b2`. Seed 17: 2026-12-27 07:31 -> 16:16; seed 18: 16:16 -> 2026-12-28 01:19.

| Seed | wP | wR | wF1 | F1-5 | AUROC Pos | AUROC Neg | AUROC Unc |
|---|---|---|---|---|---|---|---|
| 16 | 0.8463 | 0.7805 | 0.7738 | 0.6558 | 0.7861 | 0.7772 | 0.6446 |
| 17 | 0.8465 | 0.7832 | 0.7790 | 0.6628 | 0.7889 | 0.7815 | 0.6594 |
| 18 | 0.8455 | 0.7762 | 0.7731 | 0.6512 | 0.7860 | 0.7773 | 0.6521 |
| **Mean ± SD** | 0.8461 ± 0.0005 | 0.7800 ± 0.0035 | **0.7753 ± 0.0032** | **0.6566 ± 0.0058** | 0.7870 ± 0.0016 | 0.7787 ± 0.0025 | 0.6520 ± 0.0074 |

Paired study bootstrap between seeds:

| Pair | wF1 | F1-5 |
|---|---|---|
| s17 - s16 | +0.0052 [+0.0037, +0.0069] | +0.0070 [+0.0039, +0.0103] |
| s18 - s16 | -0.0007 [-0.0022, +0.0007] | -0.0046 [-0.0078, -0.0014] |
| s18 - s17 | -0.0059 [-0.0075, -0.0044] | -0.0116 [-0.0146, -0.0086] |

Reading:

- The study bootstrap does NOT cover seed noise: two of three seed pairs have CIs that exclude 0.
- The seed range (about 0.006 wF1, 0.012 F1-5) is about 3x smaller than the OFF + R1 gain on
  seed 16 (wF1 +0.0190, F1-5 +0.0365), so that gain is larger than seed noise.
- Limitation: R1 was NOT refitted on seeds 17 and 18, so OFF + R1 itself has one seed.

## 3. CPU re-analyses for the reviewers (2026-12-20)

### 3.1 Patient-level bootstrap (resampling patients, not studies)

Stage 1, OFF + R1 - OFF, test (293 patients; 1,196 PL studies from 237 patients):

| Metric | Delta | Study CI | Patient CI |
|---|---|---|---|
| wF1 (14 findings) | +0.0190 | [+0.0171, +0.0210] | [+0.0163, +0.0219] |
| F1-5 | +0.0364 | [+0.0327, +0.0404] | [+0.0308, +0.0425] |
| D1 AP_pos(T), test PL | +0.0236 | [+0.0150, +0.0312] | [+0.0158, +0.0314] |

Stage 2 (292 patients), patient CI:

| Pair | BERTScore | CheXbert micro F1-14 | CIDEr |
|---|---|---|---|
| B - A | +0.0978 [+0.0913, +0.1042] | +0.0631 [+0.0508, +0.0758] | +0.2711 [+0.2377, +0.3052] |
| C - B | +0.0019 [-0.0013, +0.0048] | +0.0083 [+0.0009, +0.0154] | +0.0060 [-0.0224, +0.0355] |
| C - A | +0.0997 [+0.0927, +0.1064] | — | +0.2771 [+0.2381, +0.3156] |
| A+R1 - A (PAPERR1) | +0.0038 [+0.0004, +0.0074] | +0.0064 [-0.0026, +0.0153] | -0.0140 [-0.0271, -0.0016] |

Every conclusion is unchanged under the patient bootstrap. One detail: the PAPERR1 - PAPER CIDEr
drop crosses 0 under the study bootstrap but excludes 0 under the patient bootstrap.

### 3.2 Subgroups and the copy-previous-report baseline

COPY = copy the patient's previous FINDINGS as the report (only for studies with a prior).

| Subgroup | Pair | n | BERTScore | CheXbert micro F1-14 | CIDEr |
|---|---|---|---|---|---|
| has prior | A - COPY | 2,508 | +0.0063 [-0.0017, +0.0142] | -0.0141 [-0.0321, +0.0037] | -0.0160 [-0.0434, +0.0117] |
| has prior | B - COPY | 2,508 | +0.1067 [+0.0991, +0.1148] | +0.0489 [+0.0323, +0.0651] | +0.2605 [+0.2208, +0.2998] |
| has prior | C - COPY | 2,508 | +0.1090 [+0.1007, +0.1174] | +0.0591 [+0.0434, +0.0762] | +0.2749 [+0.2286, +0.3218] |
| has prior | B - A | 2,508 | +0.1004 [+0.0938, +0.1070] | +0.0630 [+0.0506, +0.0757] | +0.2765 [+0.2420, +0.3108] |
| no prior | B - A | 292 | +0.0756 [+0.0609, +0.0921] | +0.0609 [+0.0207, +0.0997] | +0.2246 [+0.1224, +0.3424] |
| no prior | C - B | 292 | -0.0020 [-0.0101, +0.0050] | -0.0110 [-0.0381, +0.0153] | -0.0657 [-0.1455, +0.0082] |
| PL, cue changed by R1 | C - B | 450 | -0.0035 [-0.0121, +0.0040] | +0.0129 [-0.0116, +0.0371] | -0.0645 [-0.1487, +0.0042] |
| PL, cue changed by R1 | A+R1 - A | 929 | +0.0032 [-0.0023, +0.0088] | +0.0211 [+0.0047, +0.0371] | -0.0215 [-0.0404, -0.0041] |

(Patient CIs.) Fraction of generated text copied from the prior report, studies with a prior:
reference 0.027, A 0.017, A+R1 0.017, B 0.059, C 0.058.

Reading:

- The paper-input model A is no better than copying the previous report. B and C beat copying
  by about +0.11 BERTScore and +0.05 CheXbert.
- The context gain is not only copying: B - A is still large on the 292 studies with no prior
  (only the indication is added there), and B/C copy about 6% of their text, against 2.7% in the
  radiologists' own reports.
- R1 cues help CheXbert slightly only where they change the cue and only without context
  (A+R1 - A, +0.021), at a CIDEr cost. Descriptive; subgroups were not pre-declared.

### 3.3 Other ways to combine the lateral expert (val PL, n = 797)

Mean AP_pos over the five F1-5 findings, 3 expert seeds, 2-fold cross-fit:

| Combiner | AP_pos(T) | vs OFF | vs R1 |
|---|---|---|---|
| OFF | 0.4573 | — | — |
| R1 (log-linear, the shipped one) | 0.4737 | +0.0164 [+0.0010, +0.0332] | — |
| logit stacking | 0.4698 | +0.0125 [-0.0140, +0.0487] | -0.0039 [-0.0279, +0.0264] |
| late average, weight 0.5 | 0.4646 | +0.0073 [-0.0162, +0.0375] | -0.0091 [-0.0238, +0.0103] |
| late average, fitted weight | 0.4582 | +0.0009 [-0.0342, +0.0497] | -0.0155 [-0.0425, +0.0239] |

Only R1 has a CI above 0 against OFF; no alternative beats R1. R1 stays.

### 3.4 D2 on test (lateral-specific gain)

Test PL n = 1,196, 3 expert seeds. D1 = (OFF + L) - OFF: +0.0222 [+0.0134, +0.0304]
(NB/sqrt3 0.0018). **D2 = (OFF + C + L) - (OFF + C): +0.0182 [+0.0090, +0.0252]** (NB/sqrt3
0.0010). Dperm = -0.0220 [-0.0334, -0.0091]. Guardrail passes; single-view studies equal OFF.

⚠ D2 is only conditional evidence that the gain is lateral-specific. The pre-declared reading
was on val, where D2 stayed at the zero boundary (+0.0129 [-0.0002, +0.0279], step 0;
+0.0092 [-0.0033, +0.0234], B2a). Test was read after val had failed, so the claim
"lateral-specific" must be stated with that caveat; the established claim is still PARTIAL
("gain mostly from adding a second model").

## 4. What changes in the reported results

- Reported numbers (D-031, MAIN) are unchanged.
- New, reportable: the Stage-2 gain over the paper's input is almost entirely the context lines
  (B1 - A); Stage-1 OFF is now 3 seeds (wF1 0.7753 ± 0.0032, F1-5 0.6566 ± 0.0058); every
  headline conclusion holds under the patient bootstrap.
- Unchanged verdicts: R1 does not measurably improve reports; cutpoint cues + `oracle_mix` add
  less than the noise bar.

## Sources on the training host

`~/rq_B1_20261220/score/`, `~/rq_B2_20261220/score/`, `~/rq_Bs17_20261220/score/`
(`paper_protocol*.json`, `ce_chexbert*.json`, `radgraph.json`); queue logs `~/rq_s2_20261220.log`,
`~/rq_s1_20261220.log`; Stage-1 seeds `~/rq_s1off_score_20261228/seed_paired.json` and
`eval_s1{6,7,8}/`; re-analyses `~/rev_20261220/{summary,stage1_boot,radgraph,fusion_cmp}.json`,
`~/rev_d2_20261220/d2_test.json`. These directories hold patient-level files (generated text,
per-study arrays) and stay on the host.
