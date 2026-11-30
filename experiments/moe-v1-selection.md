# MoE checkpoint selection, before reserved evaluation

Use the predetermined final checkpoint, without selecting on test results:

- Trial `trial-20260905-204733.868335000`.
- Checkpoint `step-000224593-1788641443161613000.json`.
- 224,593 updates; 180.00056 active seconds; stopped by the duration limit.
- Frozen protocol `godelquark-moe-v1` with hash
  `356ab91adc3a7b052bae2aa5da0189bfb626f7d4bf1ecb36b08e80bfacbebf4c`.
- Same-state minute 3 and final snapshots both exist. Initialization and minutes
  1 and 2 are preserved as well.

The fixed comparator remains trial 3's final 500,000-update RNN checkpoint.
Their parameter counts, compute, initialization, and update counts differ;
the score comparison is descriptive, not a controlled MoE superiority claim.

Evaluate reserved scores once per fixed checkpoint, preserving failures. The
server may repeat the same deterministic score calculation for UI display, but
no further training or checkpoint selection uses it in this experiment.
