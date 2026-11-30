package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func randomLogicShape(r *rand.Rand, ops int) string {
	if ops == 0 {
		return "?"
	}
	op := r.Intn(3)
	if op == 0 {
		return "(!" + randomLogicShape(r, ops-1) + ")"
	}
	left := r.Intn(ops)
	symbol := "&"
	if op == 2 {
		symbol = "|"
	}
	return "(" + randomLogicShape(r, left) + symbol + randomLogicShape(r, ops-1-left) + ")"
}

func freshLogicSet(seed int64, count, minOps, maxOps int, excluded map[string]bool, name string) EvaluationSet {
	r := rand.New(rand.NewSource(seed))
	set := EvaluationSet{Protocol: name}
	for len(set.ReservedShapes) < count {
		s := randomLogicShape(r, minOps+r.Intn(maxOps-minOps+1))
		if excluded[s] {
			continue
		}
		excluded[s] = true
		set.ReservedShapes = append(set.ReservedShapes, s)
		leaves := 0
		for _, c := range s {
			if c == '?' {
				leaves++
			}
		}
		for bits := 0; bits < 1<<leaves; bits++ {
			p := instantiate(s, bits) + "."
			y, err := EvaluateSingle(p)
			if err != nil {
				panic(err)
			}
			set.Examples = append(set.Examples, Example{p, y, name})
		}
	}
	b, _ := json.Marshal(set)
	h := sha256.Sum256(b)
	set.Hash = hex.EncodeToString(h[:])
	return set
}

type ExperimentScore struct {
	Count    int       `json:"count"`
	Correct  int       `json:"correct"`
	Loss     float64   `json:"loss"`
	Failures []Failure `json:"failures"`
}

func scoreExamples(m *Model, set EvaluationSet) ExperimentScore {
	s := ExperimentScore{Count: len(set.Examples), Failures: []Failure{}}
	for _, e := range set.Examples {
		p, err := m.Forward(e.Program)
		if err != nil {
			panic(err)
		}
		bit := 0
		if p.Probabilities[0] >= .5 {
			bit = 1
		}
		s.Loss += Loss(p, e.Targets)
		if bit == e.Targets[0] {
			s.Correct++
		} else {
			s.Failures = append(s.Failures, Failure{e.Program, e.Targets, []int{bit}})
		}
	}
	s.Loss /= float64(s.Count)
	return s
}

func TestRunDiverseMoE(t *testing.T) {
	if os.Getenv("GODELQUARK_DIVERSE") != "1" {
		t.Skip("explicit local training opt-in")
	}
	root := "runs/iterations"
	if err := os.MkdirAll(root, 0755); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "diverse-moe-"+time.Now().UTC().Format("20060102-150405"))
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	excluded := map[string]bool{}
	existing := MoEEvaluation()
	for _, e := range existing.Examples {
		excluded[localizationShape(e.Program[:len(e.Program)-1])] = true
	}
	dev := freshLogicSet(91051, 32, 3, 6, excluded, "diverse-development-v1")
	final := freshLogicSet(91052, 48, 4, 7, excluded, "diverse-final-v1")
	for _, s := range trainShapes {
		delete(excluded, s)
	}
	for name, v := range map[string]any{"development.json": dev, "final-evaluation.json": final, "existing-evaluation.json": existing, "config.json": map[string]any{"architecture": "dense-moe", "parameters": MoEParameters, "seed": 1, "rate": .0003, "max_seconds": 180, "max_steps": 250000, "host": "local MacBook", "sampling": "balanced random trees, ops up to 6, structural exclusions"}} {
		if err := writeJSON(filepath.Join(dir, name), v); err != nil {
			t.Fatal(err)
		}
	}
	m := NewMoE(1)
	opt := OptimizerForSize("adam", .0003, MoEParameters)
	type saved struct {
		Step      int       `json:"step"`
		Seconds   float64   `json:"seconds"`
		Weights   []float64 `json:"weights"`
		Optimizer Optimizer `json:"optimizer"`
	}
	save := func(name string, step int, seconds float64) {
		if err := writeJSON(filepath.Join(dir, name), saved{step, seconds, m.Weights, opt}); err != nil {
			t.Fatal(err)
		}
	}
	save("minute-000.json", 0, 0)
	f, err := os.OpenFile(filepath.Join(dir, "events.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	start := time.Now()
	minute := 1
	step := 0
	bestCorrect := -1
	bestLoss := math.Inf(1)
	bestStep := 0
	var bestWeights []float64
	check := func() {
		s := scoreExamples(m, dev)
		elapsed := time.Since(start).Seconds()
		if s.Correct > bestCorrect || (s.Correct == bestCorrect && s.Loss < bestLoss) {
			bestCorrect, bestLoss, bestStep = s.Correct, s.Loss, step
			bestWeights = copyValues(m.Weights)
			save("best-development.json", step, elapsed)
		}
		if err := enc.Encode(map[string]any{"step": step, "seconds": elapsed, "correct": s.Correct, "count": s.Count, "loss": s.Loss}); err != nil {
			t.Fatal(err)
		}
		t.Logf("step %d, %.1fs: development %d/%d loss %.5f", step, elapsed, s.Correct, s.Count, s.Loss)
	}
	check()
	for step < 250000 && time.Since(start).Seconds() < 180 {
		r := rand.New(rand.NewSource(1 + int64(step)*7919))
		maxOps := 2 + step/10000
		if maxOps > 6 {
			maxOps = 6
		}
		var program string
		var target []int
		for {
			shape := randomLogicShape(r, r.Intn(maxOps+1))
			if excluded[shape] {
				continue
			}
			leaves := 0
			for _, c := range shape {
				if c == '?' {
					leaves++
				}
			}
			program = instantiate(shape, r.Intn(1<<leaves)) + "."
			target, _ = EvaluateSingle(program)
			if target[0] == step%2 {
				break
			}
		}
		p, err := m.Forward(program)
		if err != nil {
			t.Fatal(err)
		}
		g := m.backward(p, target, false).Gradient
		_, norm, _ := opt.Apply(m, g)
		if math.IsNaN(norm) || math.IsInf(norm, 0) {
			t.Fatal("nonfinite gradient")
		}
		step++
		if time.Since(start).Seconds() >= float64(minute*60) {
			save(fmt.Sprintf("minute-%03d.json", minute), step, time.Since(start).Seconds())
			minute++
		}
		if step%5000 == 0 {
			check()
		}
	}
	check()
	save("final.json", step, time.Since(start).Seconds())
	m.Weights = bestWeights
	results := map[string]any{"selected_step": bestStep, "total_steps": step, "seconds": time.Since(start).Seconds(), "existing": scoreExamples(m, existing), "fresh_final": scoreExamples(m, final), "development": scoreExamples(m, dev), "note": "Checkpoint selected using development only. Existing structural tests are previously inspected; fresh final was frozen before training."}
	if err := writeJSON(filepath.Join(dir, "results.json"), results); err != nil {
		t.Fatal(err)
	}
	t.Logf("RESULTS %s", dir)
	for _, key := range []string{"existing", "fresh_final", "development"} {
		s := results[key].(ExperimentScore)
		t.Logf("%s: %d/%d loss %.5f", key, s.Correct, s.Count, s.Loss)
	}
}

func TestRunMoEContinuation(t *testing.T) {
	parent := os.Getenv("GODELQUARK_CONTINUE")
	if parent == "" {
		t.Skip("explicit local continuation opt-in")
	}
	root := "runs/iterations"
	dir := filepath.Join(root, "continued-moe-"+time.Now().UTC().Format("20060102-150405"))
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	type saved struct {
		Step      int       `json:"step"`
		Seconds   float64   `json:"seconds"`
		Weights   []float64 `json:"weights"`
		Optimizer Optimizer `json:"optimizer"`
	}
	raw, err := os.ReadFile(filepath.Join(parent, "best-development.json"))
	if err != nil {
		t.Fatal(err)
	}
	var startCheckpoint saved
	if err = json.Unmarshal(raw, &startCheckpoint); err != nil {
		t.Fatal(err)
	}
	parentHash := sha256.Sum256(raw)
	excluded := map[string]bool{}
	existing := MoEEvaluation()
	dev := EvaluationSet{Protocol: "continued-development-v1"}
	for _, e := range existing.Examples {
		excluded[localizationShape(e.Program[:len(e.Program)-1])] = true
	}
	for _, file := range []string{"development.json", "final-evaluation.json"} {
		raw, err := os.ReadFile(filepath.Join(parent, file))
		if err != nil {
			t.Fatal(err)
		}
		var set EvaluationSet
		if err = json.Unmarshal(raw, &set); err != nil {
			t.Fatal(err)
		}
		dev.Examples = append(dev.Examples, set.Examples...)
		for _, e := range set.Examples {
			excluded[localizationShape(e.Program[:len(e.Program)-1])] = true
		}
	}
	final := freshLogicSet(91053, 24, 7, 9, excluded, "continued-final-v1")
	for _, s := range trainShapes {
		delete(excluded, s)
	}
	for name, v := range map[string]any{"development.json": dev, "final-evaluation.json": final, "config.json": map[string]any{"architecture": "dense-moe", "parameters": MoEParameters, "parent": parent, "parent_checkpoint_sha256": hex.EncodeToString(parentHash[:]), "parent_step": startCheckpoint.Step, "max_seconds": 240, "max_steps": 250000, "rate_schedule": "linear .0001 to .00001", "training_ops_max": 10}} {
		if err := writeJSON(filepath.Join(dir, name), v); err != nil {
			t.Fatal(err)
		}
	}
	m := &Model{Weights: startCheckpoint.Weights}
	if !m.IsMoE() {
		t.Fatal("not MoE")
	}
	opt := startCheckpoint.Optimizer
	save := func(name string, step int, seconds float64) {
		if err := writeJSON(filepath.Join(dir, name), saved{step, seconds, m.Weights, opt}); err != nil {
			t.Fatal(err)
		}
	}
	save("minute-000.json", startCheckpoint.Step, 0)
	f, err := os.OpenFile(filepath.Join(dir, "events.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	start := time.Now()
	minute, updates := 1, 0
	bestCorrect := -1
	bestLoss := math.Inf(1)
	bestStep := 0
	var bestWeights []float64
	check := func() {
		s := scoreExamples(m, dev)
		elapsed := time.Since(start).Seconds()
		step := startCheckpoint.Step + updates
		if s.Correct > bestCorrect || (s.Correct == bestCorrect && s.Loss < bestLoss) {
			bestCorrect, bestLoss, bestStep = s.Correct, s.Loss, step
			bestWeights = copyValues(m.Weights)
			save("best-development.json", step, elapsed)
		}
		if err := enc.Encode(map[string]any{"step": step, "seconds": elapsed, "correct": s.Correct, "count": s.Count, "loss": s.Loss}); err != nil {
			t.Fatal(err)
		}
		t.Logf("+%d, %.1fs: development %d/%d loss %.5f", updates, elapsed, s.Correct, s.Count, s.Loss)
	}
	check()
	for updates < 250000 && time.Since(start).Seconds() < 240 {
		r := rand.New(rand.NewSource(991 + int64(updates)*7919))
		var program string
		var target []int
		for {
			shape := randomLogicShape(r, r.Intn(11))
			if excluded[shape] {
				continue
			}
			leaves := 0
			for _, c := range shape {
				if c == '?' {
					leaves++
				}
			}
			program = instantiate(shape, r.Intn(1<<leaves)) + "."
			target, _ = EvaluateSingle(program)
			if target[0] == updates%2 {
				break
			}
		}
		opt.Rate = .0001 - .00009*math.Min(1, time.Since(start).Seconds()/240)
		p, err := m.Forward(program)
		if err != nil {
			t.Fatal(err)
		}
		g := m.backward(p, target, false).Gradient
		_, norm, _ := opt.Apply(m, g)
		if math.IsNaN(norm) || math.IsInf(norm, 0) {
			t.Fatal("nonfinite gradient")
		}
		updates++
		if time.Since(start).Seconds() >= float64(minute*60) {
			save(fmt.Sprintf("minute-%03d.json", minute), startCheckpoint.Step+updates, time.Since(start).Seconds())
			minute++
		}
		if updates%10000 == 0 {
			check()
		}
	}
	check()
	save("final.json", startCheckpoint.Step+updates, time.Since(start).Seconds())
	m.Weights = bestWeights
	results := map[string]any{"selected_step": bestStep, "additional_steps": updates, "seconds": time.Since(start).Seconds(), "existing": scoreExamples(m, existing), "fresh_final": scoreExamples(m, final), "development": scoreExamples(m, dev), "note": "Parent final set reused only as development. New final structures frozen before continuation and excluded from all parent/continuation training."}
	if err := writeJSON(filepath.Join(dir, "results.json"), results); err != nil {
		t.Fatal(err)
	}
	t.Logf("RESULTS %s", dir)
	for _, key := range []string{"existing", "fresh_final", "development"} {
		s := results[key].(ExperimentScore)
		t.Logf("%s: %d/%d loss %.6f", key, s.Correct, s.Count, s.Loss)
	}
}
