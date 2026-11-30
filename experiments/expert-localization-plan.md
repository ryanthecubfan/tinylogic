# Expert 2 character-localization probe

Frozen before running the probe. No training or checkpoint selection.

- Checkpoint: `trial-20260905-204733.868335000/step-000224593-1788641443161613000.json`.
- Expert: 2 (zero-based index, matching the debugger).
- Population: every depth-4 example in the existing frozen evaluation, not
  handpicked failures. The previous checkup contains 62 such examples.
- For each expression, run a separate forward pass with expert 2 disabled at
  exactly one character, for every character including the final period.
  Each pass starts from zero memory with identical weights. Interventions are
  independent, never cumulative. Other steps use their natural learned routing.
- Preserve normal and all-character removal predictions. Compare single-step
  effects for previously correct expressions harmed by all-character removal
  with previously correct expressions unaffected by that removal. Also retain
  all originally wrong expressions, separately labeled.
- Store probability, loss, decision, original routing weight, immediate and
  final memory displacement, and exact debugger replay links for every probe.
- Where available, pair harmed cases with controls of identical syntax shape
  and target answer, choosing minimum bit Hamming distance then lexical order.
  Record missing matches; do not silently loosen the match.
- Tabulate character-specific effects with their opportunity counts. Different
  symbols occur at different positions and frequencies, so this is not a
  controlled comparison of abstract operator roles.

Interpretation: a single-character failure localizes an intervention's effect,
not the expert's unique semantic function. Earlier lesions also change later
memory and routing. All-character failure without a single-character failure
is possible and will be reported. These previously inspected examples are an
exploratory mechanistic probe, not a new emergence or generalization test.
