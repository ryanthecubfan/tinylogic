package main

import (
	"math"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestSingleLanguageAndGradients(t *testing.T) {
	for program, want := range map[string]int{"0.": 0, "1.": 1, "(1&0).": 0, "((1&0)|1).": 1, "(!(1|0)).": 0} {
		y, err := EvaluateSingle(program)
		if err != nil || len(y) != 1 || y[0] != want {
			t.Fatalf("%s: %v %v", program, y, err)
		}
	}
	for _, program := range []string{"", ".", "1>.", "1.0.", "(1&0)>1>.", "(1&0)", "(1 &0).", "&10."} {
		if _, err := EvaluateSingle(program); err == nil {
			t.Fatalf("accepted %q", program)
		}
	}
	m := NewModel(1)
	o := NewOptimizer("adam", .0001)
	tr, err := PreviewSingle(m, o, "((1&0)|1).", 1, 0, "test")
	if err != nil {
		t.Fatal(err)
	}
	for k, mask := range tr.Mask {
		if mask != (k == 0) {
			t.Fatal("extra active output")
		}
	}
	for i, gradient := range tr.Backward.Gradient {
		old := m.Weights[i]
		m.Weights[i] = old + 1e-5
		plus, _ := m.Forward(tr.Program)
		m.Weights[i] = old - 1e-5
		minus, _ := m.Forward(tr.Program)
		m.Weights[i] = old
		finite := (Loss(plus, []int{1}) - Loss(minus, []int{1})) / 2e-5
		if math.Abs(finite-gradient) > 1e-7 {
			t.Fatalf("gradient %d", i)
		}
		unused := (i >= OutputStart+Hidden && i < OutputBiasStart) || i > OutputBiasStart || (i < RecurrentStart && i%Inputs == 7)
		if unused && (gradient != 0 || tr.Delta[i] != 0) {
			t.Fatalf("dormant parameter %d changed", i)
		}
	}
}

func TestSingleFrozenProtocol(t *testing.T) {
	set := SingleEvaluation()
	if !reflect.DeepEqual(set, SingleEvaluation()) {
		t.Fatal("unstable protocol")
	}
	old := map[string]bool{}
	for _, shapes := range [][]string{trainShapes, novelShapes, deepShapes} {
		for _, s := range shapes {
			old[s] = true
		}
	}
	for _, s := range freshSingleShapes {
		if old[s] {
			t.Fatal("fresh shape is not fresh", s)
		}
	}
	seen := map[string]bool{}
	for _, e := range set.Examples {
		if seen[e.Program] {
			t.Fatal("duplicate evaluation program", e.Program)
		}
		seen[e.Program] = true
		y, err := EvaluateSingle(e.Program)
		if err != nil || !reflect.DeepEqual(y, e.Targets) {
			t.Fatal("bad target")
		}
		legacy, err := Evaluate(strings.TrimSuffix(e.Program, ".") + ">.")
		if err != nil || !reflect.DeepEqual(legacy, y) {
			t.Fatal("dialect adapter changed target")
		}
	}
	for step := 0; step < 500000; step += 499 {
		e := Sample(1, step, "single")
		if strings.Contains(e.Program, ">") || len(e.Targets) != 1 {
			t.Fatal("multiple output sample")
		}
		if !reflect.DeepEqual(e, Sample(1, step, "single")) {
			t.Fatal("nondeterministic sample")
		}
		shape := strings.NewReplacer("0", "?", "1", "?").Replace(strings.TrimSuffix(e.Program, "."))
		found := false
		for _, s := range trainShapes {
			if s == shape {
				found = true
			}
		}
		if !found {
			t.Fatal("training leakage")
		}
	}
	t.Logf("Single protocol: %d examples, hash %s", len(set.Examples), set.Hash)
}

func TestSingleTrialPersistence(t *testing.T) {
	m, err := NewManager(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if err = m.Start(Config{Seed: 1, Rate: .0001, Optimizer: "adam", Mode: "single", MaxSeconds: 1, MaxSteps: 2}); err != nil {
		t.Fatal(err)
	}
	defer m.log.Close()
	deadline := time.Now().Add(5 * time.Second)
	for {
		m.mu.Lock()
		done := m.trial.Status == "completed"
		m.mu.Unlock()
		if done {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("trial timeout")
		}
		time.Sleep(time.Millisecond)
	}
	tr := *m.trial
	if tr.Protocol != SingleProtocol {
		t.Fatal("wrong protocol")
	}
	c, err := m.readCheckpoint(tr.ID, tr.Snapshots[len(tr.Snapshots)-1].File)
	if err != nil {
		t.Fatal(err)
	}
	if c.EvaluationHash != SingleEvaluation().Hash {
		t.Fatal("wrong checkpoint hash")
	}
	if _, err = m.Inspect("(1&0).", "", ""); err != nil {
		t.Fatal(err)
	}
	if _, err = m.Inspect("(1&0)>.", "", ""); err == nil {
		t.Fatal("accepted old syntax for single trial")
	}
	if _, err = AuditTrial(m.dir + "/" + tr.ID); err != nil {
		t.Fatal(err)
	}
	if err = m.Load(tr.ID, tr.Snapshots[len(tr.Snapshots)-1].File); err != nil {
		t.Fatal(err)
	}
	if m.set.Protocol != SingleProtocol {
		t.Fatal("load lost protocol")
	}
	output := m.dir + "/paired-evaluation.json"
	path := m.dir + "/" + tr.ID + "/" + tr.Snapshots[len(tr.Snapshots)-1].File
	if err = WriteSingleScore(path, output); err != nil {
		t.Fatal(err)
	}
	if err = WriteSingleScore(path, output); err == nil {
		t.Fatal("overwrote score evidence")
	}
}
