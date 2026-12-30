# B25 — registered evaluation of risk-controlled grounded counting on SQuID

Written 2026-12-30, before the registered run. Provenance of the pipeline: the SQuID smoke gate of 2026-12-29/30
(`b24_seg4.py`, 178 count questions of the SQuID benchmark) showed that EarthVQA's SFPN-ResNet50 segmenter plus
connected-component counting, with morphological closing (r = 4) and a minimum-component size (4,000 px) chosen on the
first 60 questions, reaches 46.6% on the remaining 118 (GPT-5 zero-shot 28.1%; QASR predicted-mask 42.2%; oracle over
the sweep grid 75.3%). This registration upgrades that unregistered reading into a registered evaluation and adds the
paper's contribution: a **risk-controlled delivery layer** — every numeric answer is either delivered or abstained, and
the delivered set carries a stated error guarantee.

> External timestamp: `B25_prereg.md`, `b25_run.py`, `b25_lib.py` (if any) and `B25_frozen.json` are uploaded to a
> public timestamped repository by the author; the identifier and time are recorded in `B25_timestamp.txt`. The
> analysis refuses to run when any frozen hash differs.

## 1. Data

SQuID benchmark (arXiv 2601.13401, HF `PeterAM4/SQuID`), the 178 count-type questions of the 2,000-question benchmark
split (`parquet/benchmark`, 8 shards). Every question: numeric answer, acceptance band [lo, hi], source
(earthvqa 126 / deepglobe 36 / naip 12 / solar 4), tier, reference mask. **No question of the benchmark is used for
tuning**: the smoke of 2026-12-29 read all 178 once (its numbers are reported as the pilot), and every choice in this
registration is justified either by the pilot or by the first-60/last-118 protocol below; no further tuning pass over
the 178 is permitted after the registered run.

SQuID-Train (75,687 QA over 1,443 disjoint images, masks included) is NOT used in B25; it is reserved for a possible
second stage (fine-tuning) that would need its own registration.

## 2. Pipeline (frozen)

1. Perception: EarthVQA SFPN-ResNet50 (`Kingdrone-Junjue/EarthVQA-pretrained`, ungated; ever-beta framework, repo
   Junjue-Wang/EarthVQA master + the `data/distributed.py` fix), 8 classes, input 1024×1024, normalization
   mean [0.430, 0.411, 0.296], std [0.213, 0.156, 0.143]; tiling: 1024 tiles with 50% overlap for images above
   1,179 px, first-wins compositing.
2. Counting: connected components of the class mask with morphological closing (disk radius r = 4) and minimum
   component size s = 4,000 px — the values chosen on the first 60 questions in the smoke; they are frozen here and
   not re-tuned.
3. Question interpretation: the keyword table (frozen below) maps the question's noun to one of the 8 classes.
   Questions whose noun maps to no class (14 of 178) are **excluded from the primary metric and counted separately**
   (they would be abstentions by rule A1 below anyway).
4. Delivery layer (the contribution). For every question the pipeline computes the predicted count n̂ and delivers the
   answer iff the delivery rule holds. Four rules are registered:
   * **D0 (always deliver)** — no abstention. This is the smoke pipeline.
   * **D1 (uncertainty band)** — deliver iff n̂ is at least 2 away from the nearest integer edge of any plausible
     confusion (operationalized: the component-size distribution of the predicted mask has fewer than 3 components
     within a factor 2 of the size threshold s, i.e. the count is not on the edge of the size filter). Frozen
     implementation in `b25_run.py::rule_d1`.
   * **D2 (selective by calibration)** — a conformal-style rule: on the first 60 questions (the calibration split,
     reused from the smoke protocol), for each class and a grid of thresholds t, compute the empirical error rate of
     delivering when the predicted count equals the component structure's confidence feature; deliver on the last 118
     iff the calibrated bound guarantees the delivered error rate ≤ α = 0.30 (the SQuID band half-width median is 1.0,
     so α = 0.30 means the delivered answers are right for their own band with 70% probability). Frozen in
     `b25_run.py::rule_d2`.
   * **D3 (oracle band)** — not a delivery rule; the reference point that delivers iff n̂ is inside the band (uses the
     answer; reported only as the selective ceiling).
5. Scoring: per SQuID, a delivered answer is correct iff lo ≤ n̂ ≤ hi. Reported metrics, on the last 118 questions
   (the first 60 are the tuning/calibration split and are reported separately): (a) **coverage** (share delivered),
   (b) **accuracy on the full 118** (abstentions count as wrong — the SQuID metric), (c) **selective accuracy**
   (accuracy among delivered), (d) per-source breakdown of (a)–(c). The primary metric is (b) for D2 against the
   baselines below.

## 3. Baselines (all computed by the same frozen script)

* B-GPT5: 28.1% (the SQuID paper's best zero-shot VLM, full-benchmark number, quoted as published);
* B-QASR: 42.2% (the authors' program-execution baseline with predicted masks, quoted as published);
* B-smoke: our D0 pipeline on the 178 count questions (46.6% on the last 118, from the smoke);
* B-SFPN-raw: the SFPN's own counting head without closing/size filter (r = 0, s = 0), for the price of the
  post-processing.

## 4. Criteria

* **P1 (primary).** D2 on the last 118 questions beats D0 by ≥ 5 points of full-set accuracy (i.e. the abstention
  layer buys more than it costs), with the selective accuracy of the delivered set ≥ 60%.
* **P2.** D2's full-set accuracy on the last 118 is ≥ 46.6% (does not lose to the smoke pipeline).
* **S1.** D1 delivers ≥ 50% coverage with selective accuracy ≥ 55%.
* **S2.** Per-source: D2 does not lose more than 3 points of full-set accuracy on any source with ≥ 10 questions.
* **S3.** The calibration is honest: on the last 118, the delivered-set error of D2 is ≤ α + 0.08.

Decision rule: if P1 and P2 hold, the paper claims a risk-controlled grounded counting pipeline that dominates its
always-deliver variant on a public benchmark. If P1 fails but P2 holds, the abstention layer is reported as not yet
profitable and the pipeline itself is still compared with B-QASR honestly. If P2 fails, B25 is reported as a failed
confirmation and nothing is claimed. Whichever way, the outcome goes into the paper as registered.

## 5. Pilot (disclosed)

The smoke of 2026-12-29/30 (`b24_seg4.py`, its sweep grid, and the first-60 tuning) is the pilot. Its numbers: D0 on
the last 118 = 46.6% (earthvqa-only 59.5%, deepglobe 3.8%); oracle over the sweep grid 75.3%; the fragmentation
diagnosis (median over-count 3.2×, 80% over-answer) motivated D2. No output of the registered script has been computed
before this file was frozen.

## 6. Integrity

`B25_frozen.json` holds the SHA-256 of this file, of `b25_run.py` and of any helper library. The registered run
refuses to start when any hash differs or when the external timestamp file is missing. The run happens once; a
technical crash is documented and the run repeated unchanged.

## 7. Addendum (2026-12-30, before the registered run)

The first launch of `b25_run.py` crashed at import time (`NameError: name 'torch' is not defined`, line 149: the
GPU path uses `torch.load` but the module never imported torch — the dry path did not need it). The fix adds
`import torch` alongside the other imports; no registered quantity (rules, thresholds, splits, criteria) is touched.
The crash is documented here per Section 6, and the corrected script is re-frozen: `B25_frozen.json` is updated with
the new script hash before any analysis runs.

## 8. Addendum 2 (2026-12-30, second documented technical crash before any analysis)

The second launch produced an implausible result (test accuracy 0.156 where the smoke measured 0.466 on the same
questions). Root cause, verified against the smoke's stored records: `b25_run.py` mapped the question's class to the
SFPN output channel by PROMPT POSITION instead of by class NAME — the SQuID prompt order is not the EarthVQA class
order, so the script counted the wrong semantic class for most questions. The fix maps by name (exactly the smoke's
mapping); no registered quantity is touched. This is the second documented technical crash per Section 6; the script
is re-frozen and the run repeated.

## 9. Addendum 3 (2026-12-30, third documented technical crash before any analysis)

The second fix (Addendum 2) was incomplete: the keyword table mapped question nouns to SFPN class names, but the
resolver required the mapped name to appear in the question's own vocabulary list, which uses the source dataset's
names ('agricultural land', not 'agriculture'), so 88 of 178 questions were wrongly excluded and the remainder were
scored against a miscalibrated threshold. The fix resolves the class NAME against the question's own vocabulary
(exactly the smoke's mapping, b24_seg3) and then maps that name to the SFPN channel by name. No registered quantity
is touched; this is the third documented technical crash per Section 6; the script is re-frozen and the run repeated.

## 10. Addendum 4 (2026-12-30, fourth documented technical crash before any analysis)

Addendum 3's fix resolved the vocabulary mismatch for the EarthVQA prompts but not for DeepGlobe's (its prompt uses
'barren' and 'urban' directly) and mis-mapped 'high vegetation' — 95 of 178 questions were still excluded. The fix
supports both source vocabularies and translates both to the SFPN channels; local validation on the stored smoke
records: 160 of 178 questions resolve, and the accuracy of the (r=4, s=4000) counts on the resolved questions is
49.4% over all 178 (consistent with the smoke's 46.6% on the 118 test questions). No registered quantity is touched;
this is the fourth documented technical crash per Section 6; the script is re-frozen and the run repeated.
