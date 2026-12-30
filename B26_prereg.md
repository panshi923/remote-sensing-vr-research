# B26 — registered fine-tuning of the segmenter on SQuID-Train

Written 2026-12-30, before the training run started. Parent registration: B25 (its pipeline and its failed
abstention-layer claim are the motivation). The training script `b26_ft_seg.py` and this file are frozen
(`B26_frozen.json`); the external timestamp is the GitHub upload (same repository as B25).

> External timestamp: `B26_prereg.md`, `b26_ft_seg.py`, `B26_frozen.json` uploaded to
> https://github.com/panshi923/remote-sensing-vr-research before the training run starts; recorded in
> `B26_timestamp.txt` by the author.

## 1. Question

The registered B25 run measured the pipeline D0 (EarthVQA SFPN-ResNet50 masks + connected-component counting with
closing r=4, min-size 4000) at **50.9%** full-set accuracy on the 118 held-out count questions, above both published
baselines (GPT-5 zero-shot 28.1%, QASR predicted-mask 42.2%), but the registered abstention-layer contribution failed:
the registered confidence feature (components near the size-filter edge) carried no signal (D2 delivered nothing; D1
abstained the wrong questions; all four criteria False). The registered B25 diagnosis attributed the counting errors to
fragmentation (median over-count 3.2×, 80% over-answer) and to the segmenter's vocabulary/domain limits.

**B26 hypothesis.** Fine-tuning the segmenter on SQuID-Train (75,687 QA over 1,443 disjoint images with masks,
the SQuID paper's own training split — no benchmark image is in it) reduces the segmentation fragmentation and
raises the counting accuracy that the B25 pipeline achieves, so that the abstention layer has signal to work with
in a subsequent registered run (B27).

## 2. Training (frozen recipe)

* Model: EarthVQA SFPN-ResNet50 (`Kingdrone-Junjue/EarthVQA-pretrained`, the same weights B25 used), all parameters.
* Data: SQuID-Train images+reference masks; ONE (image, mask) pair per image (the first row of the parquet for that
  image); the image and mask are resized to 1024×1024 (bicubic / nearest).
* Split: 96 random images (seed 20261230) are held out as the validation set for epoch selection; the rest train.
* Loss: the model's cross-entropy (`seg_loss`) on the resized mask; batch 4 as micro-batches of 2 (gradients summed,
  one optimizer step per group); AdamW lr 1e-4, weight decay 1e-4, cosine schedule, gradient clipping 1.0;
  8 epochs; seed 20261230 (torch and data order).
* Epoch selection: the best validation mean IoU over the 7 non-background classes on the 96 held-out images.
* The training script asserts nothing about label ids beyond logging them; the EarthVQA label convention
  (0 background, 1 building, 2 road, 3 water, 4 barren, 5 forest, 6 agriculture, 7 playground) is assumed from the
  pretrained checkpoint's provenance and is verified once by logging the label histogram of 8 validation masks
  before training.

## 3. Evaluation (frozen)

The fine-tuned segmenter replaces the pretrained one in the EXACT B25 pipeline (same tiling, closing r=4, min-size
4000, keyword table, first-60/last-118 protocol). The comparison is registered as:

* **P1 (primary).** D0 with the fine-tuned segmenter reaches ≥ 55% full-set accuracy on the last 118 questions
  (i.e. +4 points over the B25 registered 50.9%).
* **S1.** The mean fragmentation ratio (predicted components / answer) on the last 118 drops below 1.5 (B25's was
  3.2× raw before post-processing).
* **S2.** earthvqa-source accuracy ≥ 65%.
* **S3.** deepglobe accuracy improves over its B25 value (11.5%) by ≥ 10 points.

Decision rule: if P1 holds, B27 (the abstention-layer registration) proceeds with the fine-tuned segmenter as its
perception engine. If P1 fails but the segmenter's validation IoU improved, the result is reported as "perception
improved but counting did not follow", and the user decides between a second fine-tuning stage and abandoning the
line. The outcome is reported whichever way it comes out.

## 4. Pilot (disclosed)

A 1-epoch pilot was not run; the training curve is itself the evidence, and the epoch-selection rule makes the
outcome independent of any tuning pass. No benchmark question output is computed before the registered evaluation.

## 5. Integrity

`B26_frozen.json` holds the SHA-256 of this file and of `b26_ft_seg.py`. The training refuses nothing (it is
training, not analysis); the registered EVALUATION after training is the part that requires the external timestamp
and the frozen hashes of both this registration and the evaluation script (which will be written and frozen after
the training, before its run — the same procedure as B25).

## Addendum (2026-12-30, before training): mask loading fix

The first training launch crashed at the first batch: some SQuID-Train reference masks are RGB PNGs, and the batch
collation failed on mixed 2D/3D mask tensors. Fix: masks are converted to single-channel ('L') at load time. No
registered quantity (data, recipe, splits, criteria) is touched. The training is relaunched after this documented fix.
