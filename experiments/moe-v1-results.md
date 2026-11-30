# GödelQuark MoE V1: build and first run

## Delivered

- Four-expert recurrent soft mixture: 14,392 parameters, 55 shared memory values,
  one output, and parentheses retained.
- Router logits and probabilities, independent expert proposals, mixture
  arithmetic, per-expert and router gradients, and per-parameter drill-down.
- Disable, force, or equalize routing at one character or all characters in an
  isolated forward comparison. Real model weights and optimizer remain unchanged.
- Router/expert filtering in 2D matrices and the 3D scan. Layout and parameter
  limits follow the selected checkpoint, including older 4023-slot RNN trials.
- Initialization/minute/final snapshot playback and original trial evidence.
- GödelQuark branding, keeping the existing checkout/module for compatibility.

## First run

Trial `trial-20260905-204733.868335000` stopped at the planned 180-active-second
limit after 224,593 updates. Seed 1, Adam 0.0001, clipping 1, single-output
curriculum. No retry, seed search, or tuning on reserved results was performed.
The final checkpoint was fixed before reserved evaluation.

| Exact program accuracy | Previous RNN, trial 3 | GödelQuark MoE |
| --- | ---: | ---: |
| Familiar development | 78/78 (100%) | 78/78 (100%) |
| Earlier withheld compositions | 14/24 (58.33%) | 16/24 (66.67%) |
| Earlier deeper nesting | 31/58 (53.45%) | 36/58 (62.07%) |
| Trial-3 fresh compositions, now exploratory | 76/96 (79.17%) | 77/96 (80.21%) |
| Newly frozen MoE-unseen group | 167/274 (60.95%) | 194/274 (70.80%) |

The new group covers all bit assignments of 24 additional structural families,
not 274 independent structures. This is encouraging descriptive evidence, not
proof that MoE routing causes the gain: parameter counts, initialization,
training time, and update counts differ. The comparator had 500,000 updates.
Neither semantic expert specialization nor emergence is established.

## Preserved evidence

- Plan: `moe-v1-plan.md`; checkpoint selection: `moe-v1-selection.md`.
- Raw scores, example failures, and checkpoint fingerprints:
  `moe-v1-scores.json`, `moe-v1-rnn-comparison.json`.
- Trial directory: `runs/trial-20260905-204733.868335000/`.
- Final checkpoint: `step-000224593-1788641443161613000.json`.
- Initialization and minutes 1, 2, and 3 saved; final equals the minute-3 state.
- Frozen evaluation SHA256:
  `356ab91adc3a7b052bae2aa5da0189bfb626f7d4bf1ecb36b08e80bfacbebf4c`.
- All trials together consumed about 3814.32 active seconds, within the explicitly
  configured 3960-second cap. Training is stopped, not left running indefinitely.
- MacBook only; no remote machine, cloud training, or paid services used.

## Verification

Every one of 14,392 analytic gradients was checked by central differences in
normal, disabled, forced, and uniform routing. Maximum absolute errors were
1.61e-11, 1.65e-11, 6.12e-11, and 1.60e-11 respectively (tolerance 1e-7).
Fast/full backward parity, trace contribution sums, exact optimizer restart,
mixed-architecture checkpoint loading, fresh-set uniqueness, and intervention
isolation are tested.

`go test ./...`, `go test -race ./...` (123.49 seconds), `go vet ./...`, frontend
JavaScript syntax checks, and `git diff --check` passed. The training binary's
SHA256 was `ca3ea3dfa1ea4e5b5d41efd61d9f3aa86ed9af548daaa812c45785e60dd1a404`.

Browser checks confirmed component filtering, forward arithmetic, backward
inspection, a forced-routing comparison, 3D router isolation (256 points), and
legacy RNN snapshot layout. No browser errors were reported in those checks.
The tested forced-expert example changed its answer, demonstrating sensitivity
to the intervention without assigning a semantic meaning to that expert.

All four experts execute on each character; no sparse-compute claim. Router
probabilities and gradients are different quantities. Tiny gradients use
scientific notation so small nonzero values are not displayed as literal zero.
