package main

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"testing"
)

func TestOracle(t *testing.T) {
	for a := 0; a < 2; a++ {
		for b := 0; b < 2; b++ {
			program := fmt.Sprintf("(%d&%d)>(%d|%d)>(!%d)>.", a, b, a, b, a)
			got, err := Evaluate(program)
			if err != nil || !reflect.DeepEqual(got, []int{a & b, a | b, 1 - a}) {
				t.Fatalf("%s: %v %v", program, got, err)
			}
		}
	}
	for _, tc := range []struct {
		p    string
		want []int
	}{
		{"(1&(!0))>.", []int{1}},
		{"(!(1|0))>.", []int{0}},
		{"0>1>0>1>0>1>0>1>.", []int{0, 1, 0, 1, 0, 1, 0, 1}},
	} {
		got, err := Evaluate(tc.p)
		if err != nil || !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("%s: %v %v", tc.p, got, err)
		}
	}
	for _, bad := range []string{"", ".", "1>", "1>..", "1 >.", "(1)>.", "!1>.", "(1&)>.", "(1&0>.", "(1^0)>.", "1>0>1>0>1>0>1>0>1>.", "é>.", "1&0>.", "1.>"} {
		if _, err := Evaluate(bad); err == nil {
			t.Errorf("accepted invalid program %q", bad)
		}
	}
}

func TestAllParameterGradients(t *testing.T) {
	if Parameters != 4023 {
		t.Fatal(Parameters)
	}
	// Includes every symbol, nesting, repeated shared-weight use, and all output heads.
	for _, program := range []string{"1>.", "((1|0)&(!0))>(!1)>.", "0>1>0>1>0>1>0>1>."} {
		m := NewModel(7)
		target, _ := Evaluate(program)
		p, _ := m.Forward(program)
		analytic := m.Backward(p, target).Gradient
		worst := 0.0
		const epsilon = 1e-5
		for i := range m.Weights {
			original := m.Weights[i]
			m.Weights[i] = original + epsilon
			plus, _ := m.Forward(program)
			m.Weights[i] = original - epsilon
			minus, _ := m.Forward(program)
			m.Weights[i] = original
			numeric := (Loss(plus, target) - Loss(minus, target)) / (2 * epsilon)
			difference := math.Abs(numeric - analytic[i])
			worst = math.Max(worst, difference)
			if difference > 1e-7 {
				t.Fatalf("%s parameter %d analytic=%g numerical=%g", program, i, analytic[i], numeric)
			}
		}
		t.Logf("%s: checked all %d parameters; max absolute error %.3g", program, Parameters, worst)
	}
}

func TestTraceAndUpdate(t *testing.T) {
	tr, err := TrainingStep("(1&1)>(1&0)>.", 1, 0.01)
	if err != nil {
		t.Fatal(err)
	}
	if tr.LossAfter >= tr.LossBefore {
		t.Fatalf("small update failed to reduce example loss: %g -> %g", tr.LossBefore, tr.LossAfter)
	}
	if len(tr.Forward.Steps) != len(tr.Program) || len(tr.Backward.Steps) != len(tr.Program) {
		t.Fatal("incomplete trace")
	}
	sum := copyValues(tr.Backward.OutputContribution)
	for i, s := range tr.Backward.Steps {
		if s.Index != len(tr.Program)-1-i {
			t.Fatal("incorrect reverse order")
		}
		for j, g := range s.WeightContribution {
			sum[j] += g
		}
	}
	for i, g := range sum {
		if math.Abs(g-tr.Backward.Gradient[i]) > 1e-14 {
			t.Fatalf("gradient contributions disagree at %d", i)
		}
		if tr.WeightsAfter[i] != tr.WeightsBefore[i]+tr.Delta[i] {
			t.Fatalf("update disagrees at %d", i)
		}
	}
	for k := 2; k < Outputs; k++ {
		if tr.Mask[k] || tr.Backward.LogitGradient[k] != 0 {
			t.Fatal("unused output contributes loss")
		}
		for j := 0; j < Hidden; j++ {
			if tr.Delta[OutputStart+k*Hidden+j] != 0 {
				t.Fatal("masked output weights updated")
			}
		}
		if tr.Delta[OutputBiasStart+k] != 0 {
			t.Fatal("masked output bias updated")
		}
	}
	for j := 0; j < Hidden; j++ {
		if tr.Forward.Steps[0].Before[j] != 0 {
			t.Fatal("initial memory must be zero")
		}
	}
	for i := 1; i < len(tr.Forward.Steps); i++ {
		if !reflect.DeepEqual(tr.Forward.Steps[i].Before, tr.Forward.Steps[i-1].After) {
			t.Fatal("broken forward history")
		}
	}
	data, err := json.Marshal(tr)
	if err != nil {
		t.Fatal(err)
	}
	var decoded Trace
	if err = json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(tr, decoded) {
		t.Fatal("trace JSON does not round trip")
	}
	again, _ := TrainingStep(tr.Program, 1, 0.01)
	if !reflect.DeepEqual(tr, again) {
		t.Fatal("seeded trace is not deterministic")
	}
	t.Logf("One-step loss %.9f -> %.9f", tr.LossBefore, tr.LossAfter)
}
