# Raw named-input RNN: direct temporal credit assignment

The discrete-stack search learned lookup, NOT and OR on their tested domains,
but retained AND errors. In the polished checkpoint, an arbitrary final
classifier could get at most 6,092/6,144 training cases right with its greedy
prefix states fixed, exactly its best score. Opposing labels have identical
terminal observations. Single-action counterfactual training did not repair it.

Test a separate architecture, not a claimed replacement of the earlier model:
64 continuous tanh recurrent units, 34 raw input features (18 tokens including
EOF, plus 16 one-hot register bindings), one final sigmoid bit. Parameter count
is 34*64 + 64*64 + 64 + 64 + 1 = 6,401. No parser, discrete stack, intermediate
labels, teacher actions or copied weights. BPTT carries final-bit cross-entropy
through every memory update. Grammar validity is not learned in this experiment.

Two scratch seeds 1 and 2. Same frozen lookup/gate datasets as previous trials;
all prior probes are validation, not fresh confirmation. Lookup then gates,
promote after two perfect full-training checks 500 updates apart. Balance task
types and answer classes, with half the batch from current training failures
when available. Adam .001, clip 1, batch 32; 10,000 lookup and 15,000 gate updates,
120-second cap per stage. Select on training accuracy then final loss. Do not
evaluate validation/composition until both training runs finish. Preserve all
earlier selected weights; save initial/minute/5,000-update/selected/last weights,
optimizer, source and dataset hashes, events, failures and forward traces.

This tests whether a direct gradient through learned memory avoids the observed
credit-assignment failure. It does not guarantee length or compositional
generalization, and it does not establish an external-memory algorithm. Training
is local to the MacBook; no remote or paid compute. Run with
`GODELQUARK_NAMED_RNN=1 go test -run '^TestRunNamedRNN$' -v -count=1 -timeout 12m`.

## Follow-up: learn short nesting, reserve fresh structures

Both scratch seeds solved all 6,144 primitive training and 6,144 validation cases,
but not nesting. With `GODELQUARK_RNN_COMPOSE=1`, start each seed from its own
saved final-only primitive model, reset Adam, and retain all primitive examples.
Phase 1 adds all 15 two-operation shapes with four randomized A-H bindings each.
Phase 2 adds 16 additional three/four-operation shapes, also with four bindings.
Registers remain even-parity training versus odd-parity validation. Existing
two-gate probes are no longer an untouched test once these shapes are trained.

Before training, freeze 32 NEW shapes excluding all training shapes and earlier
composition-probe shapes: 16 with three/four operations, 16 with five/seven
operations (including six). Test all 256 registers for each, 8,192 cases total.
Do not inspect these final results before both seeds finish. Limits: 15,000
updates or 180 seconds per phase. Keep exact full-training promotion and
training-only model selection. This is continuation, not a new scratch run.

## Training-only follow-up: late learning-rate reduction

The initial composition curriculum did not reach its exact-training promotion
criterion within 15,000 updates. Without reading its new structural test scores,
run `GODELQUARK_RNN_ANNEAL=1` with the same composition protocol and parents.
Replay each phase's first 15,000 updates at .001, then use .0002 through update
25,000 and .00005 afterward, up to 30,000 updates / 180 seconds per phase.
No architecture, example, feedback or test selection change. Validate the replay
against the original 15,000-update snapshots. Test scores remain uninspected
until both follow-up seeds finish; earlier training evidence alone motivates this.
