package main

import (
	"encoding/json"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func logicStressSet() EvaluationSet {
	set := EvaluationSet{Protocol: "depth-stress-v1"}
	add := func(p, g string) {
		y, err := EvaluateSingle(p + ".")
		if err != nil {
			panic(err)
		}
		set.Examples = append(set.Examples, Example{p + ".", y, g})
	}
	for _, depth := range []int{8, 16, 32, 64, 128, 256, 512} {
		for _, initial := range []string{"0", "1"} {
			p := initial
			for i := 0; i < depth; i++ {
				p = "(!" + p + ")"
			}
			add(p, "not_chain")
			for _, op := range []string{"&", "|"} {
				for _, bit := range []string{"0", "1"} {
					left, right := initial, initial
					for i := 0; i < depth; i++ {
						left = "(" + left + op + bit + ")"
						right = "(" + bit + op + right + ")"
					}
					add(left, "left_chain")
					add(right, "right_chain")
				}
			}
		}
	}
	r := rand.New(rand.NewSource(991057))
	for i := 0; i < 200; i++ {
		shape := randomLogicShape(r, 12+r.Intn(9))
		for j := 0; j < 4; j++ {
			add(instantiate(shape, r.Int()), "random_long")
		}
	}
	return set
}

func TestRunMoEStress(t *testing.T) {
	dir := os.Getenv("GODELQUARK_STRESS")
	if dir == "" {
		t.Skip("explicit frozen stress evaluation")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "best-development.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Weights []float64 `json:"weights"`
	}
	if err = json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	m := &Model{Weights: c.Weights}
	set := logicStressSet()
	score := scoreExamples(m, set)
	data, err := json.MarshalIndent(map[string]any{"protocol": set.Protocol, "score": score}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(filepath.Join(dir, "stress-results.json"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.Write(data); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	t.Logf("depth stress: %d/%d; failures preserved", score.Correct, score.Count)
}
