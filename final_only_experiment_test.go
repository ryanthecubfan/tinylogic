package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

type finalDecision struct {
	X      []int
	H, P   []float64
	Action int
}

func finalSample(p []float64, r *rand.Rand) int {
	u := r.Float64()
	for a, v := range p {
		u -= v
		if u < 0 {
			return a
		}
	}
	return len(p) - 1
}

// Labels are consulted only after execution has ended.
func finalRollout(m *RejectStack, e RejectionCase, r *rand.Rand) ([]finalDecision, float64) {
	var decisions []finalDecision
	tr, err := m.runPolicy(e.Program, false, func(x []int, h, p []float64, _ int) int {
		a := finalSample(p, r)
		decisions = append(decisions, finalDecision{x, h, p, a})
		return a
	})
	if err == nil && !tr.Rejected && tr.Output == e.Target {
		return decisions, 1
	}
	return decisions, 0
}

// Gradient descent on -advantage*log(policy(action)) - beta*entropy.
// Entropy is a local exploration regularizer on visited states, not a teacher.
func finalGradient(m *RejectStack, d finalDecision, advantage, beta float64, g []float64) {
	entropy := 0.0
	for _, p := range d.P {
		if p > 0 {
			entropy -= p * math.Log(p)
		}
	}
	var dh [StackHidden]float64
	for a, p := range d.P {
		v := advantage * p
		if a == d.Action {
			v -= advantage
		}
		if p > 0 {
			v += beta * p * (math.Log(p) + entropy)
		}
		g[RejectOutputBias+a] += v
		for i, h := range d.H {
			g[RejectOutput+a*StackHidden+i] += v * h
			dh[i] += v * m.Weights[RejectOutput+a*StackHidden+i]
		}
	}
	for i, h := range d.H {
		v := dh[i] * (1 - h*h)
		g[RejectBias+i] += v
		for _, j := range d.X {
			g[i*RejectInputs+j] += v
		}
	}
}

// Counterfactual action values come only from running each candidate to its
// final answer. No intermediate target or Boolean rule is supplied.
func finalCounterfactual(m *RejectStack, e RejectionCase, r *rand.Rand) (finalDecision, []float64) {
	var decisions []finalDecision
	_, _ = m.runPolicy(e.Program, false, func(x []int, h, p []float64, a int) int {
		decisions = append(decisions, finalDecision{x, h, p, a})
		return a
	})
	at := r.Intn(len(decisions))
	values := make([]float64, RejectActions)
	for action := range values {
		step := 0
		tr, err := m.runPolicy(e.Program, false, func(_ []int, _ []float64, _ []float64, a int) int {
			if step == at {
				a = action
			}
			step++
			return a
		})
		if err == nil && !tr.Rejected && tr.Output == e.Target {
			values[action] = 1
		}
	}
	return decisions[at], values
}

func finalCounterfactualGradient(m *RejectStack, d finalDecision, values []float64, beta float64, g []float64) {
	expected := 0.0
	for a, p := range d.P {
		expected += p * values[a]
	}
	// Sum weighted score-function gradients; probabilities/values are held
	// constant here to obtain the derivative of -sum_a policy(a)*value(a).
	for a, p := range d.P {
		chosen := d
		chosen.Action = a
		finalGradient(m, chosen, p*(values[a]-expected), 0, g)
	}
	finalGradient(m, d, 0, beta, g)
}

func finalExploration(p []float64, epsilon float64) []float64 {
	q := make([]float64, len(p))
	for a, v := range p {
		q[a] = (1-epsilon)*v + epsilon/float64(len(p))
	}
	return q
}

// Marginalize the final response, not intermediate actions. The label is read
// only after the trajectory is complete; all 14 terminal logits remain present.
func finalDenseRollout(m *RejectStack, e RejectionCase, r *rand.Rand, epsilon float64) ([]finalDecision, float64, bool) {
	var decisions []finalDecision
	_, _ = m.runPolicy(e.Program, false, func(x []int, h, p []float64, a int) int {
		if x[0] != 9 {
			a = finalSample(finalExploration(p, epsilon), r)
		}
		decisions = append(decisions, finalDecision{x, h, p, a})
		return a
	})
	last := decisions[len(decisions)-1]
	if last.X[0] != 9 {
		return decisions, -10, false
	}
	prob := last.P[10+e.Target]
	if prob <= math.Exp(-10) {
		return decisions, -10, false
	}
	return decisions, math.Log(prob), true
}

func finalCases(set EvaluationSet) []RejectionCase {
	rows := make([]RejectionCase, 0, len(set.Examples))
	for _, e := range set.Examples {
		rows = append(rows, RejectionCase{e.Program, true, e.Targets[0], e.Group})
	}
	return rows
}

func finalPools() ([][]RejectionCase, []RejectionCase, []RejectionCase) {
	pools := make([][]RejectionCase, 5)
	for _, p := range exhaustiveLogicPrograms(2) {
		y, err := EvaluateSingle(p + ".")
		if err != nil {
			panic(err)
		}
		ops := strings.Count(p, "!") + strings.Count(p, "&") + strings.Count(p, "|")
		for stage := ops; stage < 5; stage++ {
			pools[stage] = append(pools[stage], RejectionCase{p + ".", true, y[0], "training"})
		}
	}
	excluded := map[string]bool{}
	train := freshLogicSet(92101, 24, 3, 4, excluded, "final-only-training")
	for _, e := range finalCases(train) {
		ops := strings.Count(e.Program, "!") + strings.Count(e.Program, "&") + strings.Count(e.Program, "|")
		for stage := ops; stage < 5; stage++ {
			pools[stage] = append(pools[stage], e)
		}
	}
	dev := finalCases(freshLogicSet(92102, 16, 3, 5, excluded, "final-only-development"))
	final := finalCases(freshLogicSet(92103, 24, 5, 7, excluded, "final-only-held-out"))
	return pools, dev, final
}

func finalProbe(pool []RejectionCase, seed int64) []RejectionCase {
	if len(pool) <= 200 {
		return pool
	}
	r := rand.New(rand.NewSource(seed))
	perm := r.Perm(len(pool))
	probe := make([]RejectionCase, 200)
	for i := range probe {
		probe[i] = pool[perm[i]]
	}
	return probe
}

func finalBaseline(rows []RejectionCase) map[string]int {
	ones := 0
	for _, e := range rows {
		ones += e.Target
	}
	return map[string]int{"count": len(rows), "always_zero_correct": len(rows) - ones, "always_one_correct": ones}
}

func TestFinalOnlyGradient(t *testing.T) {
	m := NewRejectStack(7, nil)
	x := rejectInput(6, [4]int{1, 2, 0, 5})
	for _, advantage := range []float64{-0.7, 0, 0.8} {
		h, p, _ := m.classify(x)
		g := make([]float64, RejectParameters)
		finalGradient(m, finalDecision{x, h, p, 8}, advantage, .01, g)
		loss := func() float64 {
			_, p, _ := m.classify(x)
			v := -advantage * math.Log(p[8])
			for _, q := range p {
				v += .01 * q * math.Log(q)
			}
			return v
		}
		for i, w := range m.Weights {
			m.Weights[i] = w + 1e-5
			plus := loss()
			m.Weights[i] = w - 1e-5
			minus := loss()
			m.Weights[i] = w
			if math.Abs((plus-minus)/2e-5-g[i]) > 1e-7 {
				t.Fatalf("gradient %d advantage %g", i, advantage)
			}
		}
	}
}

func TestFinalOnlyProtocol(t *testing.T) {
	pools, dev, final := finalPools()
	seen := map[string]int{}
	for partition, rows := range [][]RejectionCase{pools[4], dev, final} {
		unique := map[string]bool{}
		for _, e := range rows {
			if unique[e.Program] {
				t.Fatal("duplicate input", e.Program)
			}
			unique[e.Program] = true
			shape := localizationShape(strings.TrimSuffix(e.Program, "."))
			if prev, ok := seen[shape]; ok && prev != partition {
				t.Fatal("shape leakage", shape)
			}
			seen[shape] = partition
			y, err := EvaluateSingle(e.Program)
			if err != nil || y[0] != e.Target || independentLogic(e.Program) != e.Target {
				t.Fatal("bad final label", e.Program)
			}
		}
	}
	m := NewRejectStack(1, nil)
	for _, e := range append(pools[1], RejectionCase{Program: "01."}) {
		a, ae := m.Run(e.Program, true)
		b, be := m.runPolicy(e.Program, true, func(_ []int, _ []float64, _ []float64, a int) int { return a })
		if !reflect.DeepEqual(a, b) || fmt.Sprint(ae) != fmt.Sprint(be) {
			t.Fatal("VM mismatch")
		}
	}
	r := rand.New(rand.NewSource(55))
	counts := [3]int{}
	for i := 0; i < 100000; i++ {
		counts[finalSample([]float64{.1, .2, .7}, r)]++
	}
	for i, p := range []float64{.1, .2, .7} {
		if math.Abs(float64(counts[i])/100000-p) > .005 {
			t.Fatal("sampling mismatch")
		}
	}
	if _, err := m.runPolicy("0.", false, func([]int, []float64, []float64, int) int { return 14 }); err == nil {
		t.Fatal("bad policy accepted")
	}
	t.Logf("frozen protocol sizes: train %d dev %d final %d", len(pools[4]), len(dev), len(final))
}

func TestFinalOnlyRewardIsolation(t *testing.T) {
	m := NewRejectStack(4, nil)
	// Changing the answer cannot affect any action or observed state. Only the
	// terminal reward may change, under otherwise identical randomness.
	for seed := int64(0); seed < 100; seed++ {
		a, _ := finalRollout(m, RejectionCase{Program: "(1&0).", Valid: true, Target: 0}, rand.New(rand.NewSource(seed)))
		b, _ := finalRollout(m, RejectionCase{Program: "(1&0).", Valid: true, Target: 1}, rand.New(rand.NewSource(seed)))
		if !reflect.DeepEqual(a, b) {
			t.Fatal("target leaked into policy")
		}
	}
}

func TestFinalOnlyCounterfactualGradient(t *testing.T) {
	m := NewRejectStack(9, nil)
	x := rejectInput(6, [4]int{1, 2, 0, 5})
	h, p, a := m.classify(x)
	g := make([]float64, RejectParameters)
	values := []float64{0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1}
	finalCounterfactualGradient(m, finalDecision{x, h, p, a}, values, .01, g)
	loss := func() float64 {
		_, p, _ := m.classify(x)
		v := 0.0
		for a, q := range p {
			v -= q * values[a]
			v += .01 * q * math.Log(q)
		}
		return v
	}
	for i, w := range m.Weights {
		m.Weights[i] = w + 1e-5
		plus := loss()
		m.Weights[i] = w - 1e-5
		minus := loss()
		m.Weights[i] = w
		if math.Abs((plus-minus)/2e-5-g[i]) > 1e-7 {
			t.Fatal("counterfactual gradient", i)
		}
	}
	// Counterfactual observations do not depend on the answer, only their values.
	d0, v0 := finalCounterfactual(m, RejectionCase{Program: "0.", Target: 0}, rand.New(rand.NewSource(8)))
	d1, v1 := finalCounterfactual(m, RejectionCase{Program: "0.", Target: 1}, rand.New(rand.NewSource(8)))
	if !reflect.DeepEqual(d0, d1) {
		t.Fatal("counterfactual target leakage")
	}
	for a := range v0 {
		if v0[a]+v1[a] > 1 {
			t.Fatal("conflicting reward")
		}
	}
}

func TestFinalOnlyExplorationGradient(t *testing.T) {
	m := NewRejectStack(12, nil)
	x := rejectInput(1, [4]int{0, 7, 7, 7})
	h, p, a := m.classify(x)
	q := finalExploration(p, .1)
	g := make([]float64, RejectParameters)
	finalGradient(m, finalDecision{x, h, p, a}, .9*p[a]/q[a], 0, g)
	loss := func() float64 { _, p, _ := m.classify(x); return -math.Log(finalExploration(p, .1)[a]) }
	for i, w := range m.Weights {
		m.Weights[i] = w + 1e-5
		plus := loss()
		m.Weights[i] = w - 1e-5
		minus := loss()
		m.Weights[i] = w
		if math.Abs((plus-minus)/2e-5-g[i]) > 1e-7 {
			t.Fatal("exploration gradient", i)
		}
	}
	for seed := int64(0); seed < 100; seed++ {
		d0, _, _ := finalDenseRollout(m, RejectionCase{Program: "0.", Target: 0}, rand.New(rand.NewSource(seed)), .1)
		d1, _, _ := finalDenseRollout(m, RejectionCase{Program: "0.", Target: 1}, rand.New(rand.NewSource(seed)), .1)
		if !reflect.DeepEqual(d0, d1) {
			t.Fatal("dense target leakage")
		}
	}
}

func TestVerifyFinalOnlyExperiment(t *testing.T) {
	dir := os.Getenv("GODELQUARK_VERIFY_FINAL_ONLY")
	if dir == "" {
		t.Skip("explicit frozen final-only verification")
	}
	read := func(name string, value any) []byte {
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if err = json.Unmarshal(raw, value); err != nil {
			t.Fatal(err)
		}
		return raw
	}
	var datasets struct {
		Training    [][]RejectionCase `json:"training_pools"`
		Development []RejectionCase   `json:"development"`
		Final       []RejectionCase   `json:"final"`
	}
	manifest := read("datasets.json", &datasets)
	var config struct {
		Hash string `json:"dataset_sha256"`
	}
	read("config.json", &config)
	if fmt.Sprintf("%x", sha256.Sum256(manifest)) != config.Hash {
		t.Fatal("manifest hash mismatch")
	}
	for _, rows := range [][]RejectionCase{datasets.Training[4], datasets.Development, datasets.Final} {
		for _, e := range rows {
			if independentLogic(e.Program) != e.Target {
				t.Fatal("independent oracle disagreement")
			}
		}
	}
	var stored struct{ Training, Development, Final RejectionScore }
	read("results.json", &stored)
	var selected, last RejectStack
	selectedRaw := read("selected.json", &selected)
	read("last.json", &last)
	for i, rows := range [][]RejectionCase{datasets.Training[4], datasets.Development, datasets.Final} {
		s := scoreRejection(&selected, rows)
		want := []RejectionScore{stored.Training, stored.Development, stored.Final}[i]
		if s.Correct != want.Correct || s.Count != want.Count || s.RuntimeErrors != want.RuntimeErrors || s.Rejected != want.Rejected {
			t.Fatal("recorded score mismatch")
		}
	}
	var preserved map[string]string
	read("preserved-checkpoints.json", &preserved)
	for p, want := range preserved {
		raw, err := os.ReadFile(p)
		if err != nil || fmt.Sprintf("%x", sha256.Sum256(raw)) != want {
			t.Fatal("original weights changed")
		}
	}
	// A post-training control only; never supplies weights or action labels to training.
	controlPath := "runs/iterations/neural-stack-reject-scratch-20260905-223433/seed-1/selected.json"
	raw, err := os.ReadFile(controlPath)
	if err != nil {
		t.Fatal(err)
	}
	var control RejectStack
	if err = json.Unmarshal(raw, &control); err != nil {
		t.Fatal(err)
	}
	byStage := map[string]any{}
	for stage, rows := range datasets.Training {
		byStage[fmt.Sprint(stage)] = map[string]any{"selected": scoreRejection(&selected, rows), "last": scoreRejection(&last, rows)}
	}
	verification := map[string]any{"independent_labels_checked": len(datasets.Training[4]) + len(datasets.Development) + len(datasets.Final), "selected_sha256": fmt.Sprintf("%x", sha256.Sum256(selectedRaw)), "prior_checkpoints_unchanged": len(preserved), "cumulative_training_stages": byStage, "supervised_control_training": scoreRejection(&control, datasets.Training[4]), "supervised_control_development": scoreRejection(&control, datasets.Development), "supervised_control_final": scoreRejection(&control, datasets.Final)}
	if err = writeJSON(filepath.Join(dir, "verification.json"), verification); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewSource(93111))
	var sampled []any
	for _, p := range []string{"0.", "1.", "(!1).", "(1&0).", "(!(1|0)).", "((1&0)|(!0))."} {
		tr, runErr := selected.runPolicy(p, true, func(_ []int, _ []float64, prob []float64, _ int) int { return finalSample(prob, r) })
		sampled = append(sampled, map[string]any{"trace": tr, "error": fmt.Sprint(runErr), "target": independentLogic(p)})
	}
	if err = writeJSON(filepath.Join(dir, "sampled-traces.json"), sampled); err != nil {
		t.Fatal(err)
	}
	t.Logf("Verified %d labels; %d preserved checkpoints; selected final %d/%d", len(datasets.Training[4])+len(datasets.Development)+len(datasets.Final), len(preserved), stored.Final.Correct, stored.Final.Count)
}

func TestRunFinalOnlyExperiment(t *testing.T) {
	if os.Getenv("GODELQUARK_FINAL_ONLY") != "1" {
		t.Skip("explicit local final-only training opt-in")
	}
	seed, limit, entropy, focus, threshold := int64(1), 30000, .01, false, 1.0
	broad := false
	repair, parentPath := false, ""
	dense, epsilon := false, 0.0
	variant := "pilot"
	if raw := os.Getenv("GODELQUARK_FINAL_CONFIG"); raw != "" {
		var cfg struct {
			Seed      int64
			Updates   int
			Entropy   float64
			Focus     bool
			Threshold float64
			Variant   string
			Broad     bool
			Repair    bool
			Parent    string
			Dense     bool
			Epsilon   float64
		}
		if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
			t.Fatal(err)
		}
		if cfg.Seed < 1 || cfg.Updates < 1 || cfg.Updates > 300000 || cfg.Entropy < 0 || cfg.Entropy > 1 || cfg.Threshold < .5 || cfg.Threshold > 1 || !safeName(cfg.Variant) {
			t.Fatal("invalid final-only config")
		}
		seed, limit, entropy, focus, threshold, variant = cfg.Seed, cfg.Updates, cfg.Entropy, cfg.Focus, cfg.Threshold, cfg.Variant
		broad = cfg.Broad
		repair, parentPath = cfg.Repair, cfg.Parent
		dense, epsilon = cfg.Dense, cfg.Epsilon
		if epsilon < 0 || epsilon > .5 || dense && repair {
			t.Fatal("invalid exploration config")
		}
	}
	root := filepath.Join("runs/iterations", "final-only-stack-"+variant+"-"+time.Now().UTC().Format("20060102-150405.000000000"))
	if err := os.Mkdir(root, 0755); err != nil {
		t.Fatal(err)
	}
	saveJSON := func(name string, v any) {
		if err := writeJSON(filepath.Join(root, name), v); err != nil {
			t.Fatal(err)
		}
	}
	pools, dev, final := finalPools()
	if variant != "pilot" {
		// Previously inspected final examples are development, not fresh evidence.
		dev = append(dev, final...)
		excluded := map[string]bool{}
		for _, rows := range [][]RejectionCase{pools[4], dev} {
			for _, e := range rows {
				excluded[localizationShape(strings.TrimSuffix(e.Program, "."))] = true
			}
		}
		final = finalCases(freshLogicSet(94101, 48, 5, 8, excluded, "final-only-search-reserved-v2"))
		if broad {
			dev = append(dev, final...)
			additional := finalCases(freshLogicSet(95100, 128, 3, 6, excluded, "final-only-broader-training-v3"))
			for _, e := range additional {
				ops := strings.Count(e.Program, "!") + strings.Count(e.Program, "&") + strings.Count(e.Program, "|")
				if ops > 4 {
					ops = 4
				}
				for stage := ops; stage < 5; stage++ {
					pools[stage] = append(pools[stage], e)
				}
			}
			final = finalCases(freshLogicSet(95101, 48, 6, 9, excluded, "final-only-search-reserved-v3"))
			if dense {
				dev = append(dev, final...)
				final = finalCases(freshLogicSet(96101, 48, 6, 10, excluded, "final-only-search-reserved-v4"))
			}
		}
	}
	probes := make([][]RejectionCase, 5)
	partitions := map[string]int{}
	for partition, rows := range [][]RejectionCase{pools[4], dev, final} {
		for _, e := range rows {
			shape := localizationShape(strings.TrimSuffix(e.Program, "."))
			if previous, ok := partitions[shape]; ok && previous != partition {
				t.Fatal("experiment shape leakage", shape)
			}
			partitions[shape] = partition
			if independentLogic(e.Program) != e.Target {
				t.Fatal("experiment label mismatch")
			}
		}
	}
	buckets := make([][2][]RejectionCase, 5)
	for stage, pool := range pools {
		probes[stage] = finalProbe(pool, int64(93000+stage))
		for _, e := range pool {
			buckets[stage][e.Target] = append(buckets[stage][e.Target], e)
		}
	}
	saveJSON("datasets.json", map[string]any{"training_pools": pools, "curriculum_probes": probes, "development": dev, "final": final})
	manifest, err := os.ReadFile(filepath.Join(root, "datasets.json"))
	if err != nil {
		t.Fatal(err)
	}
	saveJSON("config.json", map[string]any{"architecture": "neural-stack-reject-v1", "parameters": RejectParameters, "supervision": "final-answer-only", "seed": seed, "sampling_seed": 92109 + seed, "dataset_sha256": fmt.Sprintf("%x", sha256.Sum256(manifest)), "optimizer": "Adam", "rate": .001, "clip": 1, "groups": 8, "rollouts_per_group": 8, "entropy_bonus": entropy, "temperature": 1, "limit_seconds": 300, "limit_updates": limit, "focus_errors": focus, "promotion_threshold": threshold, "variant": variant, "broad": broad, "selection": "development correct, tie-break full training correct", "plan": "experiments/final-only-plan.md"})
	// Read-only fingerprints of all prior successful checkpoints, never training input.
	preserved := map[string]string{}
	paths, err := filepath.Glob("runs/iterations/neural-stack*/seed-*/selected.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range paths {
		raw, e := os.ReadFile(p)
		if e != nil {
			t.Fatal(e)
		}
		preserved[p] = fmt.Sprintf("%x", sha256.Sum256(raw))
	}
	saveJSON("preserved-checkpoints.json", preserved)
	m := NewRejectStack(seed, nil)
	if parentPath != "" {
		if !strings.HasPrefix(parentPath, "runs/iterations/final-only-stack-") || filepath.Clean(parentPath) != parentPath {
			t.Fatal("parent must be a local final-only experiment")
		}
		raw, err := os.ReadFile(parentPath)
		if err != nil {
			t.Fatal(err)
		}
		var parent struct {
			Supervision string    `json:"supervision"`
			Weights     []float64 `json:"weights"`
		}
		if err = json.Unmarshal(raw, &parent); err != nil || parent.Supervision != "final-answer-only" || len(parent.Weights) != RejectParameters {
			t.Fatal("parent is not a compatible final-only model")
		}
		m.Weights = parent.Weights
		saveJSON("parent.json", map[string]any{"path": parentPath, "sha256": fmt.Sprintf("%x", sha256.Sum256(raw)), "optimizer": "reset Adam; new sampling seed", "repair": repair})
	}
	saveJSON("method.json", map[string]any{"counterfactual_repair": repair, "parent": parentPath, "task_feedback": "final answer only", "dense_terminal": dense, "epsilon": epsilon})
	opt := OptimizerForSize("adam", .001, RejectParameters)
	wrapper := &Model{Weights: m.Weights}
	r := rand.New(rand.NewSource(92109 + seed))
	step, stage, streak, minute := 0, 0, 0, 1
	if parentPath != "" {
		stage = 4
	}
	start := time.Now()
	checkpoint := func(name string, weights []float64, optimizer Optimizer, s int, seconds float64) {
		saveJSON(name, map[string]any{"architecture": "neural-stack-reject-v1", "supervision": "final-answer-only", "weights": weights, "parameters": RejectParameters, "seed": seed, "step": s, "seconds": seconds, "optimizer": optimizer})
	}
	checkpoint("minute-000.json", m.Weights, opt, 0, 0)
	f, err := os.OpenFile(filepath.Join(root, "events.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	bestDev, bestTrain, bestStep, bestSeconds := -1, -1, 0, 0.0
	var bestWeights []float64
	var bestOpt Optimizer
	rewards, episodes := 0.0, 0
	var hard [2][]RejectionCase
	check := func(advance bool) {
		ds := scoreRejection(m, dev)
		ts := scoreRejection(m, pools[4])
		cs := scoreRejection(m, probes[stage])
		if ds.Correct > bestDev || (ds.Correct == bestDev && ts.Correct > bestTrain) {
			bestDev, bestTrain, bestStep, bestSeconds = ds.Correct, ts.Correct, step, time.Since(start).Seconds()
			bestWeights = copyValues(m.Weights)
			bestOpt = opt.Clone()
		}
		event := map[string]any{"step": step, "seconds": time.Since(start).Seconds(), "stage": stage, "curriculum_correct": cs.Correct, "curriculum_count": cs.Count, "training_correct": ts.Correct, "training_count": ts.Count, "development_correct": ds.Correct, "development_count": ds.Count, "development_runtime_errors": ds.RuntimeErrors, "sampled_rewards": rewards, "sampled_episodes": episodes}
		if err := enc.Encode(event); err != nil {
			t.Fatal(err)
		}
		t.Logf("step %d %.1fs stage %d probe %d/%d train %d/%d dev %d/%d sampled %.0f/%d", step, time.Since(start).Seconds(), stage, cs.Correct, cs.Count, ts.Correct, ts.Count, ds.Correct, ds.Count, rewards, episodes)
		rewards, episodes = 0, 0
		if advance {
			if float64(cs.Correct) >= threshold*float64(cs.Count) {
				streak++
			} else {
				streak = 0
			}
			if streak >= 3 && stage < 4 {
				stage++
				streak = 0
			}
		}
		if focus {
			hard = [2][]RejectionCase{}
			for _, e := range pools[stage] {
				tr, err := m.Run(e.Program, false)
				if err != nil || tr.Rejected || tr.Output != e.Target {
					hard[e.Target] = append(hard[e.Target], e)
				}
			}
		}
	}
	check(false)
	t.Logf("ARTIFACTS %s", root)
	for step < limit && time.Since(start).Seconds() < 300 {
		g := make([]float64, RejectParameters)
		for group := 0; group < 8; group++ {
			bucket := buckets[stage][group%2]
			if focus && group < 4 && len(hard[group%2]) > 0 {
				bucket = hard[group%2]
			}
			e := bucket[r.Intn(len(bucket))]
			if repair {
				d, values := finalCounterfactual(m, e, r)
				grad := make([]float64, RejectParameters)
				finalCounterfactualGradient(m, d, values, entropy, grad)
				for i, v := range grad {
					g[i] += v / 8
				}
				for _, v := range values {
					rewards += v
				}
				episodes += RejectActions
				continue
			}
			var traces [8][]finalDecision
			var scores [8]float64
			var terminal [8]bool
			total := 0.0
			for k := 0; k < 8; k++ {
				if dense {
					traces[k], scores[k], terminal[k] = finalDenseRollout(m, e, r, epsilon)
				} else {
					traces[k], scores[k] = finalRollout(m, e, r)
				}
				total += scores[k]
			}
			rewards += total
			episodes += 8
			for k, trace := range traces {
				advantage := scores[k] - (total-scores[k])/7
				for _, d := range trace {
					if dense && d.X[0] == 9 {
						if terminal[k] {
							d.Action = 10 + e.Target
							finalGradient(m, d, 1.0/64, 0, g)
						}
						continue
					}
					factor := 1.0
					if dense {
						factor = (1 - epsilon) * d.P[d.Action] / finalExploration(d.P, epsilon)[d.Action]
					}
					finalGradient(m, d, factor*advantage/64, entropy/(64*float64(len(trace))), g)
				}
			}
		}
		_, norm, _ := opt.Apply(wrapper, g)
		if math.IsNaN(norm) || math.IsInf(norm, 0) {
			t.Fatal("nonfinite gradient")
		}
		step++
		if time.Since(start).Seconds() >= float64(minute*60) {
			checkpoint(fmt.Sprintf("minute-%03d.json", minute), m.Weights, opt, step, time.Since(start).Seconds())
			minute++
		}
		if step%200 == 0 {
			check(true)
		}
	}
	check(false)
	trainingSeconds := time.Since(start).Seconds()
	checkpoint("last.json", m.Weights, opt, step, trainingSeconds)
	checkpoint("selected.json", bestWeights, bestOpt, bestStep, bestSeconds)
	selected := &RejectStack{Weights: bestWeights}
	result := map[string]any{"updates": step, "training_seconds": trainingSeconds, "selected_step": bestStep, "curriculum_stage_reached": stage, "training": scoreRejection(selected, pools[4]), "development": scoreRejection(selected, dev), "final": scoreRejection(selected, final), "training_baseline": finalBaseline(pools[4]), "development_baseline": finalBaseline(dev), "final_baseline": finalBaseline(final), "last_training": scoreRejection(m, pools[4]), "last_development": scoreRejection(m, dev), "last_final": scoreRejection(m, final)}
	saveJSON("results.json", result)
	for i, p := range []string{"0.", "1.", "(!1).", "(1&0).", "(!(1|0)).", "((1&0)|(!0))."} {
		tr, runErr := selected.Run(p, true)
		saveJSON(fmt.Sprintf("trace-%02d.json", i), map[string]any{"trace": tr, "error": fmt.Sprint(runErr)})
	}
	for p, before := range preserved {
		raw, e := os.ReadFile(p)
		if e != nil || fmt.Sprintf("%x", sha256.Sum256(raw)) != before {
			t.Fatal("prior checkpoint changed", p)
		}
	}
	saveJSON("preservation-verified.json", preserved)
	fs := scoreRejection(selected, final)
	t.Logf("RESULT %s selected step %d final %d/%d runtime errors %d stage %d", root, bestStep, fs.Correct, fs.Count, fs.RuntimeErrors, stage)
}
