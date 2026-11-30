# GödelQuark MoE V1

Frozen before the first MoE training run. Local MacBook only; preserve all
earlier trials and their schemas. Brand changes to GödelQuark; checkout path
and Go module remain `tiny-logic` to avoid breaking existing links/artifacts.

## Architecture

- Four independent expert transforms, each 8 input symbols + 55 shared memory
  values -> 55 tanh proposals. 3520 parameters per expert.
- Router: the same input and previous memory -> four softmax mixture weights.
  256 parameters. No prescribed expert meanings and no load-balancing loss in
  this initial experiment. Collapse or lack of specialization is a possible result.
- Shared memory becomes the weighted sum of expert proposals at each character.
- Final shared state -> one sigmoid output. 56 parameters.
- Total 14,392 trainable parameters. All four experts run; no sparse-compute claim.
- Input grammar remains one parenthesized Boolean expression followed by `.`.

## Bounded trial

- Fresh seeded initialization (seed 1), Adam 0.0001, gradient clipping 1.
- Same single-output sample stream and curriculum as trial 3.
- Stop at 500,000 updates or 180 active seconds, whichever comes first.
- User-authorized short MoE run: combined allowance 3960 seconds. Previous
  3634.32 consumed seconds stay charged. Do not silently extend this run.
- Save initialization, each active minute, final weights, optimizer state,
  frozen evaluation, and event history. No automatic retries or seed search.
- Fix the final checkpoint before reserved evaluation. Earlier tests are
  exploratory; `moe_unseen` contains all assignments for 24 additional structures
  selected algorithmically with seed 240905, excluding every earlier family.
- Compare against trial 3's fixed final checkpoint on those same structures.
  Report actual update/time budgets; an unequal-compute comparison is not evidence
  that MoE architecture alone improved performance.

## Inspector and interventions

- Normal replay shows router logits, probabilities, expert proposals, mixture,
  shared memory, and complete backward contributions, with component drill-down.
- Disable an expert (renormalize surviving logits), force one expert, or force
  equal routing at one character or all characters. Use identical model weights
  and a separate forward pass. Never mutate a training checkpoint.
- Finite-difference all parameters in normal, disabled, forced, and uniform
  routing; check fast/full backward equivalence and optimizer restart equality.
- Preserve earlier RNN replay and weight-history layouts alongside MoE layouts.
- Routing preference, sensitivity, and semantic specialization are distinct.
  A colorful routing plot or changed prediction does not establish emergence.
