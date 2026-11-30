# Lower-rate comparison results

## Outcome

Reducing Adam's learning rate from 0.001 to 0.0001 improved short-run
development loss and accuracy stability. It did not establish dependable
compositional generalization. Training is stopped; original evidence is intact.

## Controlled comparison

Both runs used seed 1, the same initialization and deterministic training
sequence, 4023 parameters, original curriculum, and gradient clipping at 1.
The comparison uses exactly 500,000 updates, not unequal wall-clock durations.

| Development measure | Original 0.001 | Follow-up 0.0001 |
| --- | ---: | ---: |
| Accuracy at 500,000 updates | 77/78 (98.72%) | 78/78 (100%) |
| Mean accuracy over last 50,000 updates | 96.83% | 99.99% |
| Loss at 500,000 updates | 0.0149450 | 0.0000002533 |

The original final checkpoint at 10 million updates scored 56/78 (71.79%).
An original checkpoint at 516,368 updates still scores 78/78; it was identified
without replacing or overwriting any checkpoint. Thus the follow-up is not a
new peak accuracy claim. It is a promising short-run setting, from one seed.
Its behavior after millions more updates remains untested.

## Frozen-checkpoint reserved evaluation

The final follow-up checkpoint was selected in `lower-rate-selection.md`
before evaluating reserved groups. No subsequent tuning was performed.

| Group | Fully correct programs | Accuracy |
| --- | ---: | ---: |
| Familiar single-output development | 78/78 | 100% |
| Withheld compositions | 14/24 | 58.33% |
| Deeper nesting | 25/58 | 43.10% |
| Two-output evaluation | 16/16 | 100% |
| Eight-output stress rows | 0/32 | 0% |

Eight-output bit accuracy is 184/256 (71.88%), despite no fully correct vectors.
The eight-output fixture repeats four unique programs across 32 rows; it is
not 32 independent cases and needs expansion in a future protocol. The two-output
fixture uses training shapes and does not prove unseen structural composition.
Always-zero accuracy is 50% on withheld composition and 63.79% on deeper nesting,
so these results do not establish robust reasoning. Known-shape development
examples are not held-out instances of the training grammar.

## Evidence and limits

- Original: `runs/trial-20260905-185229.282710000/`.
- Follow-up: `runs/trial-20260905-195850.170727000/`.
- Selected checkpoint: `step-000500000-1788638487679797000.json` in the follow-up folder.
- Raw scores and example failures: follow-up `summary.json` and `events.jsonl`.
- Development-only checkpoint audits: `original-checkpoint-audit.json` and `lower-rate-checkpoint-audit.json` beside this report.
- Follow-up active training: 156.22 seconds; combined active training: 3515.78 seconds (58 minutes 36 seconds), within the original one-hour allowance.
- Host verified as a local MacBook. No remote training used.
- Initialization, minute, and final snapshots retained for both trials.
- Verification: `go test ./...`, `go test -race ./...`, `go vet ./...`, and `git diff --check` passed.

The current checkpoint remains available in the local debugger. The new
read-only audit CLI preserves inputs, excludes reserved test groups, and refuses
to overwrite reports. Reserved scores are now known; future model changes
informed by them require a fresh final test set for an honest generalization claim.
