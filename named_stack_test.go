package main

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestNamedDimensionsAndGradients(t *testing.T) {
	for width, want := range map[int]int{8: 5198, 16: 6734} {
		m, err := NewNamedStack(width, 1, nil)
		if err != nil || m.parameters() != want {
			t.Fatal("wrong dimensions", width)
		}
	}
	m, _ := NewNamedStack(8, 2, nil)
	x := m.input(17, [4]int{5, 7, 7, 7}, registerAssignment(8, 173))
	g, _ := m.gradient(x, 1)
	loss := func() float64 { _, p, _ := m.classify(x); return -math.Log(p[1]) }
	for i, w := range m.Weights {
		m.Weights[i] = w + 1e-5
		a := loss()
		m.Weights[i] = w - 1e-5
		b := loss()
		m.Weights[i] = w
		if math.Abs((a-b)/2e-5-g[i]) > 1e-7 {
			t.Fatal("named gradient", i)
		}
	}
}

func TestNamedRegisterAndOracle(t *testing.T) {
	for _, text := range []string{"", "010", "0000000x", "000000000"} {
		if _, err := ParseRegister(text, 8); err == nil {
			t.Fatal("bad register accepted")
		}
	}
	c, err := ParseNamedCircuit("((A|B)&(!(A&B))).", 8)
	if err != nil {
		t.Fatal(err)
	}
	inputCount := 0
	fanout := map[string]int{}
	for _, n := range c.Nodes {
		if n.Kind == "input" {
			inputCount++
		}
		for _, id := range n.Inputs {
			fanout[id]++
		}
	}
	if inputCount != 2 || fanout["input-A"] != 2 || fanout["input-B"] != 2 {
		t.Fatal("fanout not shared", c)
	}
	for bits := 0; bits < 256; bits++ {
		reg := registerAssignment(8, bits)
		got, err := c.Evaluate(reg)
		if err != nil || got != reg[0]^reg[1] {
			t.Fatal("xor oracle", bits)
		}
	}
	for _, p := range []string{"I.", "A", "(A&).", "AA.", "(A B)."} {
		if _, err := ParseNamedCircuit(p, 8); err == nil {
			t.Fatal("bad grammar accepted", p)
		}
	}
	if _, err := ParseNamedCircuit("P.", 16); err != nil {
		t.Fatal(err)
	}
}

func TestNamedTransferAndRawInputs(t *testing.T) {
	parent := NewRejectStack(3, nil)
	before := copyValues(parent.Weights)
	m, _ := NewNamedStack(8, 4, parent)
	for bits := 0; bits < 256; bits++ {
		reg := registerAssignment(8, bits)
		top := [4]int{1, 2, 0, 5}
		for token := 0; token < 10; token++ {
			_, a, _ := parent.classify(rejectInput(token, top))
			_, b, _ := m.classify(m.input(token, top, reg))
			if !reflect.DeepEqual(a, b) {
				t.Fatal("literal transfer changed")
			}
		}
	}
	if !reflect.DeepEqual(before, parent.Weights) {
		t.Fatal("parent changed")
	}
	reg, _ := ParseRegister("10000000", 8)
	// Force a push at every character so this test observes the raw A category,
	// independent of how a random network happens to terminate.
	for i := m.output(); i < len(m.Weights); i++ {
		m.Weights[i] = 0
	}
	m.Weights[m.outputBias()] = 10
	tr, _ := m.Run("A.", reg, true)
	if tr.Steps[0].Symbol != "A" || tr.Steps[0].Inputs[0] != 10 {
		t.Fatal("variable substituted before network")
	}
	if _, err := m.Run("I.", reg, false); err == nil || !strings.Contains(err.Error(), "outside") {
		t.Fatal("unknown binding")
	}
	if _, err := m.Run("A.", nil, false); err == nil {
		t.Fatal("missing binding")
	}
}
