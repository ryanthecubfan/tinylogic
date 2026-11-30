# Trial 3 results: one output, parentheses retained

## Outcome

Simplifying to one output did not produce a clear generalization breakthrough.
It improved six examples on the previously inspected deeper-nesting set, but
only one example on the fresh comparison. This one-seed experiment does not
establish a reliable advantage, a parameter-capacity limit, or emergence.

| Exact program accuracy | Trial 2: multiple outputs | Trial 3: one output |
| --- | ---: | ---: |
| Familiar development | 78/78 (100%) | 78/78 (100%) |
| Earlier withheld combinations, now exploratory | 14/24 (58.33%) | 14/24 (58.33%) |
| Earlier deeper nesting, now exploratory | 25/58 (43.10%) | 31/58 (53.45%) |
| Fresh compositions | 75/96 (78.12%) | 76/96 (79.17%) |

The fresh set covers all bit assignments of ten additional expression shapes,
not 96 independently chosen structures. Both checkpoints were fixed in advance;
each received its native terminator. The one-example fresh-set difference is
too small to call a dependable improvement from one run.

## What changed

- Parentheses, operators, recurrent state size, seed, and learning rate remained.
- Training programs contain one expression followed by `.`; no `>` input.
- Only the first output contributes to loss. The other seven heads and the
  unused input column stay parked, keeping the original 4023-slot layout and
  exact initialization. Task-active slots: 3576; dormant slots: 447.
- Same 300/1800 lesson thresholds; no switch to multiple-output examples.
- Same 500,000-update endpoint. Training token count and compute are not matched,
  because single-output programs are shorter.

## Evidence

- Trial ID: `trial-20260905-202455.855712000`.
- Final checkpoint: `step-000500000-1788640018916008000.json`.
- Active training time: 118.54 seconds. Combined trials: 3634.32 seconds
  (60 minutes 34 seconds), within the approved 3780-second cap.
- Initialization, minute 1, and final snapshots are preserved. Training ended
  before minute 2; no minute-2 snapshot was fabricated.
- Trial artifacts: `runs/trial-20260905-202455.855712000/`, including frozen
  evaluation JSON, checkpoint optimizer state, summary, and append-only events.
- Raw paired scores, failures, and checkpoint SHA256 fingerprints:
  `trial3-single-scores.json` and `trial2-single-comparison-scores.json`.
- Pre-training plan: `single-output-plan.md`; pre-evaluation selection:
  `single-output-selection.md`.
- The server records the same final scores for display in the debugger; this
  repeated deterministic calculation did not influence model selection.
- Training stopped at the predetermined endpoint. No extra tuning was performed.

## Interpretation

Generalization is success on cases outside training. These fresh structures
provide a limited measurement of it. They do not show that the model discovered
a general Boolean evaluation procedure. A stronger mechanistic claim would
require examining the learned computation, testing targeted interventions,
replicating across seeds, and evaluating a broader independent test set.
Snapshots and bright gradients alone do not establish such a mechanism.
