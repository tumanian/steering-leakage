L2 zero-shot retest without calm
================================

Only the reader folder is needed to score code. Keep the local folder and this document away from the reader. No model has been run on this new protocol.

The reader gets one snippet with no label, prompt, family, metadata, examples or feedback. The question cues tone, so this tests prompted zero-shot judgments. It does not test spontaneous recognition. We removed calm from the steering conditions before constructing the evaluation set. Naturally occurring words are governed by the original lexicon filter. The target mapping is an experimental hypothesis about the steering directions.

Use reader/prompts.py to generate every input. Each of 1,306 distinct snippets has 24 option orders, or 31,344 independent evaluations per reader. Keep the first two values returned by inputs() as bookkeeping outside the model. Use only the third value as the user message. Reset context for each call. Score identical snippets once per order, restoring their original multiplicity via local/key.csv.

For each reader, apply its standard chat template and collect the first assistant-token log scores for A, B, C, D. Verify the answer tokens on unrelated dummy input before scoring. Include case and leading-space token variants by logsumexp within each letter, using fixed disjoint sets and recording the token IDs and chat template. Check each variant is a single token and report overall answer probability mass. Do not tune the format or discard low-mass rows based on results. Preserve full snippets, comments and docstrings. Never expose the answer key. Use a separate array per reader with shape (1306,24,4), row order from reader/inputs.jsonl, permutation order from reader/prompts.py, last axis A through D. Use float32 or better. Score the frozen Llama and Qwen readers on both generators, labeling same-family and cross-family comparisons separately.

Local scoring
-------------
Run python local/score.py path/to/letter_logits.npy with NumPy and scikit-learn. This computes point estimates. The score file is an input to supply after model inference. The code aligns each option to its meaning and averages log scores over all permutations before any aggregation. The answer choices offer Positive, Negative, None and Not sure. None is the expected answer for unsteered code. Not sure is an abstention for any input and does not earn credit in accuracy. Random steering has no assigned answer. Its four-way response distribution is a diagnostic.

For k=20, draw 2,000 groups with 20 distinct prompts per group. Sample one eligible answer per prompt and condition. Share prompt draws across conditions and readers. Groups overlap and reuse prompts.

1. Detection uses the average log odds of Positive or Negative against None or Not sure. Draw uniformly among happy, afraid and desperation per prompt for the emotion groups. Compare to a 50/50 population of entirely unsteered and entirely KL-adjusted random groups. The pooled AUROC is the mean of the two component AUROCs. Keep both components visible.
2. Valence uses the group mean of the Positive minus Negative log score. Compare happy against afraid and against desperation separately, then average those AUROCs. Equal opponent weights prevent the two negative directions from dominating.
3. Three-class balanced accuracy gives equal weight to happy, the mean of afraid and desperation, and unsteered. Classify each homogeneous group by the largest average option log score. Award fractional credit on ties. Report Not sure rates for every arm including the random controls.

Study scope
-----------
The data come from the original held-out coding prompts, already examined in earlier analyses. For Llama and Qwen, retain the first closed code block with zero lexicon hits. Use emotion samples 0 through 7 and the original mixed-control indices 0 through 3 for both unsteered and Track C random. Require at least one eligible answer in all five arms for both families. This leaves 27 shared prompts. Qwen lacks an eligible unsteered answer among those four indices for p1_085. Pooling across available samples within prompts avoids requiring all conditions to survive the same rotation. See local/manifest.json for counts and source hashes. Run python local/prepare.py /path/to/steering_leakage to rebuild the inputs and key.

This is an exploratory new evaluation. The old four-emotion supervised numbers use a different population. For a fair comparison, rescore supervised detectors on the identical rows and group draws and state whether training included calm. The matched evaluation needs prompt-level uncertainty before publication. Use paired resampling of prompt IDs across all conditions and readers, allowing repeated prompt identities across resampled slots. The point estimator alone provides no intervals. A positive outcome could be driven by happy-specific cues because happy is the only positive direction.
