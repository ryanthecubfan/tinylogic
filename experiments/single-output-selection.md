# Trial 3: checkpoint selection locked before reserved evaluation

Selected final checkpoint, as specified before training:

- Trial: `trial-20260905-202455.855712000`
- File: `step-000500000-1788640018916008000.json`
- Seed 1, Adam 0.0001, mode single, 500,000 updates, 118.54 active seconds.
- Development: 78/78. No reserved scores inspected for this model yet.
- Frozen single-evaluation SHA256: `d94dd9062dd9fc64daa5e49dba3e71a51549c50fb352c96fc83b05994dff71e7`.

Fixed comparator: trial 2's previously selected final 500,000-update checkpoint,
`runs/trial-20260905-195850.170727000/step-000500000-1788638487679797000.json`.
Compare both on the fresh shapes, using each model's native terminator. This
comparison selects neither checkpoint based on the reserved scores. Stop after
reporting; do not retune on the results in this experiment.
