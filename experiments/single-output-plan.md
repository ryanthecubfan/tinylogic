# Trial 3: one output, parentheses retained

Frozen before training on 2026-09-05, following the user's approval of this
specific simplification. This is not prefix notation or the slower curriculum.

## Configuration

- Input grammar: exactly one existing parenthesized expression followed by `.`.
- Example: `((1&0)|1).` -> `1`. No `>` is fed into the model.
- Same seed 1, fresh initialization, 55 hidden cells and 4023 stored weights.
- Only output head 0 contributes to loss; seven unused heads and the unused
  `>` input column remain at initialization. There are 3576 task-active parameter
  slots. Retaining the layout avoids changing recurrent capacity or initialization.
- Adam 0.0001, gradient clipping 1, unchanged optimizer and gradient equations.
- Existing training shapes only. Same lesson boundaries at steps 300 and 1800;
  continue single nested expressions instead of switching to multiple outputs.
- Stop at 500,000 updates or 180 active seconds, whichever occurs first.
- MacBook only. User-approved short follow-up: combined cap raised from 3600
  to 3780 active seconds; consumed time from earlier trials remains charged.

## Evaluation and evidence

- `boolean-single-v1` freezes all 78 familiar single-output cases, the previous
  structural tests (now exploratory), and all assignments of ten additional
  fresh shapes listed in `single.go`. Reject duplicate programs and overlap of
  fresh shapes with any prior training or test shapes in automated tests.
- The full evaluation JSON and hash are saved in the trial directory before
  initialization or any weight update.
- Save initialization, every active minute, final checkpoint, trial events,
  and development measurements every 500 updates.
- Select the final checkpoint before querying reserved scores. No retuning on
  these results. Compare fresh-shape results with the fixed trial-2 final model,
  adapting only each model's required terminator (`.` versus `>.`).
- Report known-shape accuracy separately from novel structures; one seed and
  a finite test set are not proof of general reasoning or emergence.
- This changes the single-output task package: number of requested outputs,
  separator removal, and resulting sequence lengths. It does not isolate their
  individual contributions or match training FLOPs with the multi-output run.
