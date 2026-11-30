# Selection frozen before reserved evaluation

2026-09-05: no reserved evaluation scores have been inspected for this comparison.

Select the final checkpoint of `trial-20260905-195850.170727000`:
`step-000500000-1788638487679797000.json`.

Reasons restricted to development data:

- At the same 500,000 updates: lower rate 78/78, original 77/78.
- Trailing 50,000-update development mean: lower rate 99.987179%, original 96.833333%.
- Final development loss: lower rate 0.000000253270747, original 0.0149450176.
- Only the learning rate changed, from 0.001 to 0.0001. Same seed and training stream.

The original run also contains an earlier checkpoint with 78/78 development
accuracy. Therefore this is evidence of better short-run loss and stability,
not a new maximum development accuracy and not proof of long-run stability.

Next action: evaluate the selected final checkpoint once on the frozen reserved
groups using the server evaluator. Preserve its scores, including failures.
No further training or checkpoint selection will use those results in this
comparison. Future tuning informed by them requires a fresh final test set.
