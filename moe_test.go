package main

import (
	"encoding/json"
	"math"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestMoEGradients(t *testing.T) {
	if MoEParameters != 14392 {
		t.Fatal(MoEParameters)
	}
	count := 0
	for _, b := range MoEBlocks() {
		if b.Offset != count {
			t.Fatal("layout gap")
		}
		count += b.Rows * b.Columns
	}
	if count != MoEParameters {
		t.Fatal("layout count")
	}
	m := NewMoE(1)
	for _, v := range []*Intervention{nil, {Mode: "disable", Expert: 2, At: 2}, {Mode: "force", Expert: 1, At: -1}, {Mode: "uniform", At: 1}} {
		program := "(!(1&0))."
		y, _ := EvaluateSingle(program)
		p, err := m.forwardMoE(program, v)
		if err != nil {
			t.Fatal(err)
		}
		full := m.Backward(p, y)
		fast := m.backward(p, y, false)
		for _, s := range p.Steps {
			total := 0.0
			for _, r := range s.Routing {
				total += r
			}
			if math.Abs(total-1) > 1e-12 {
				t.Fatal("routing not normalized")
			}
			for i, h := range s.After {
				sum := 0.0
				for e, r := range s.Routing {
					sum += r * s.ExpertValues[e][i]
				}
				if math.Abs(sum-h) > 1e-12 {
					t.Fatal("mixture mismatch")
				}
			}
		}
		maxErr := 0.0
		for i, g := range full.Gradient {
			if math.Abs(g-fast.Gradient[i]) > 1e-12 {
				t.Fatalf("fast/full mismatch %d", i)
			}
			old := m.Weights[i]
			m.Weights[i] = old + 1e-5
			plus, _ := m.forwardMoE(program, v)
			m.Weights[i] = old - 1e-5
			minus, _ := m.forwardMoE(program, v)
			m.Weights[i] = old
			numeric := (Loss(plus, y) - Loss(minus, y)) / 2e-5
			err := math.Abs(numeric - g)
			maxErr = math.Max(maxErr, err)
			if err > 1e-7 {
				t.Fatalf("gradient %d: analytic %g numeric %g intervention %+v", i, g, numeric, v)
			}
			sum := full.OutputContribution[i]
			for _, s := range full.Steps {
				sum += s.WeightContribution[i]
			}
			if math.Abs(sum-g) > 1e-12 {
				t.Fatal("trace contributions do not sum")
			}
		}
		t.Logf("MoE all %d gradients, intervention %+v, max error %.3g", MoEParameters, v, maxErr)
	}
}

func TestMoEFrozenSplitAndManager(t *testing.T) {
	set := MoEEvaluation()
	if !reflect.DeepEqual(set, MoEEvaluation()) {
		t.Fatal("unstable split")
	}
	seen := map[string]bool{}
	families := map[string]bool{}
	for _, e := range set.Examples {
		if seen[e.Program] {
			t.Fatal("duplicate evaluation")
		}
		seen[e.Program] = true
		y, err := EvaluateSingle(e.Program)
		if err != nil || !reflect.DeepEqual(y, e.Targets) {
			t.Fatal("bad target")
		}
		if e.Group == "moe_unseen" {
			families[strings.NewReplacer("0", "?", "1", "?").Replace(e.Program)] = true
		}
	}
	if len(families) != 24 {
		t.Fatal("expected 24 fresh families")
	}
	m, err := NewManager(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	c := Config{Architecture: "moe", Seed: 1, Rate: .0001, Optimizer: "adam", Mode: "single", MaxSteps: 2, MaxSeconds: 1}
	if err = m.Start(c); err != nil {
		t.Fatal(err)
	}
	defer func() { m.log.Close() }()
	deadline := time.Now().Add(5 * time.Second)
	for {
		m.mu.Lock()
		done := m.trial.Status == "completed"
		m.mu.Unlock()
		if done {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("timeout")
		}
		time.Sleep(time.Millisecond)
	}
	id := m.trial.ID
	name := m.trial.Snapshots[len(m.trial.Snapshots)-1].File
	cp, err := m.readCheckpoint(id, name)
	if err != nil {
		t.Fatal(err)
	}
	if len(cp.Weights) != 14392 || len(cp.Optimizer.M) != 14392 || cp.EvaluationHash != set.Hash {
		t.Fatal("checkpoint mismatch")
	}
	w := copyValues(m.model.Weights)
	o := m.opt.Clone()
	step := m.trial.Step
	result, err := m.Intervene("((1&0)|1).", id, name, Intervention{Mode: "disable", Expert: 0, At: 2})
	if err != nil {
		t.Fatal(err)
	}
	if result.Forward.Steps[2].Routing[0] != 0 || !reflect.DeepEqual(w, m.model.Weights) || !reflect.DeepEqual(o, m.opt) || m.trial.Step != step {
		t.Fatal("intervention mutated trial or failed")
	}
	if err = m.Load(id, name); err != nil {
		t.Fatal(err)
	}
	if !m.model.IsMoE() || m.set.Hash != set.Hash {
		t.Fatal("load lost architecture")
	}
	if err = m.Stop(); err != nil {
		t.Fatal(err)
	}
	if err = m.Start(Config{Seed: 1, Rate: .0001, Optimizer: "adam", Mode: "single", MaxSteps: 1, MaxSeconds: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err = m.readCheckpoint(id, name); err != nil {
		t.Fatal("cannot inspect old MoE from RNN trial", err)
	}
	if err = m.Stop(); err != nil {
		t.Fatal(err)
	}
	t.Logf("Frozen MoE split: %d total examples; 24 new families; %s", len(set.Examples), set.Hash)
}

func TestMoEPreviewAndResume(t *testing.T) {
	m := NewMoE(7)
	o := OptimizerForSize("adam", .0001, MoEParameters)
	update := func(m *Model, o *Optimizer, i int) {
		e := Sample(7, i, "single")
		p, _ := m.Forward(e.Program)
		o.Apply(m, m.backward(p, e.Targets, false).Gradient)
	}
	for i := 0; i < 5; i++ {
		update(m, &o, i)
	}
	w := copyValues(m.Weights)
	before := o.Clone()
	tr, err := PreviewSingle(m, o, "((1&0)|1).", 7, 5, "test")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(w, m.Weights) || !reflect.DeepEqual(before, o) || len(tr.Mask) != 1 || tr.ParameterCount != 14392 {
		t.Fatal("preview mutated or wrong shape")
	}
	data, _ := json.Marshal(Checkpoint{Weights: w, Optimizer: o})
	var c Checkpoint
	if err := json.Unmarshal(data, &c); err != nil {
		t.Fatal(err)
	}
	other := &Model{Weights: c.Weights}
	for i := 5; i < 10; i++ {
		update(m, &o, i)
		update(other, &c.Optimizer, i)
	}
	if !reflect.DeepEqual(m.Weights, other.Weights) || !reflect.DeepEqual(o, c.Optimizer) {
		t.Fatal("resume mismatch")
	}
	for _, v := range []*Intervention{{Mode: "bad"}, {Mode: "force", Expert: 4}, {Mode: "disable", At: -2}, {Mode: "uniform", At: 999}} {
		if _, err = m.forwardMoE("1.", v); err == nil {
			t.Fatal("invalid intervention accepted")
		}
	}
}
