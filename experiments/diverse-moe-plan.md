# Diverse raw-character MoE trial

Motivation: the existing 14,392-parameter model repeatedly sampled only 15
training shapes with at most two operators. Pair lesions localize vulnerabilities
in 18/20 selected cases but do not identify an exclusive operator expert.
Before adding parameters, test broader nested input coverage.

Architecture and initialization remain the existing dense MoE (seed 1).
Training changes jointly: random structures with up to six operators, gradually
introduced; balanced target sampling; Adam 0.0003 with norm clipping 1.
This is a targeted candidate, not a single-factor causal comparison.

Reserve, serialize, and hash before training:

- Existing 530 examples, with old development considered familiar and all
  other old structural shapes excluded from training.
- New development: 32 disjoint shapes with 3-6 operators, all assignments.
- New final: 48 disjoint shapes with 4-7 operators, all assignments.
- The new development and final shapes are mutually disjoint and absent from
  all earlier structural sets. Exclude both from training at shape level.

Training limit: 180 seconds or 250,000 updates, whichever first. Measure new
development every 5,000 updates and select by accuracy, then loss, then earlier
step. Do not inspect final scores until the selected checkpoint is frozen.
Save initialization, each minute, final weights, best development weights and
optimizer, and JSONL development events. Start from random weights, not a
previous checkpoint already shaped by test inspection.

At the end score the selected checkpoint on all existing and fresh final
examples. A failure is retained and informs a new experiment with a new fresh
final set, not another attempt to call this test set unseen.
