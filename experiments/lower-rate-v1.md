# Lower learning rate comparison

Planned before starting the follow-up trial on 2026-09-05.

- Host: a local MacBook only; no remote training.
- Preserve original trial `trial-20260905-185229.282710000` without modification.
- Fresh initialization, seed 1, 4023 parameters, Adam, original curriculum and deterministic sample stream.
- Change only the learning rate: 0.001 to 0.0001.
- Stop at 500,000 updates or 180 active seconds, whichever comes first. The server's combined 3600-second allowance remains enforced.
- Compare development accuracy and loss with the original history at the same update count, plus the trailing 50,000-update mean.
- Audit saved checkpoints on development examples only. Select by accuracy, then lower loss, then earlier snapshot order. These are known-shape, single-output examples, not evidence of generalization.
- Do not query withheld-composition, deeper-nesting, or reserved multi-output evaluation groups for tuning.
- Keep every initialization, minute snapshot, completion checkpoint, event log, and summary. No architecture or curriculum change in this comparison.
- One seed and a short run can identify a promising setting, not establish reproducibility or long-run stability.
