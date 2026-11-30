package main

import (
	"bytes"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestExpertCheckup(t *testing.T) {
	dir := t.TempDir()
	trialDir := filepath.Join(dir, "trial-fixture")
	if err := os.Mkdir(trialDir, 0755); err != nil {
		t.Fatal(err)
	}
	c := Checkpoint{Schema: "tiny-logic.checkpoint.v1", TrialID: "trial-fixture", Config: Config{Architecture: "moe", Seed: 1, Rate: .0001, Optimizer: "adam", Mode: "single", MaxSeconds: 1, MaxSteps: 1}, Protocol: MoEEvaluation().Protocol, EvaluationHash: MoEEvaluation().Hash, Weights: NewMoE(1).Weights, Optimizer: OptimizerForSize("adam", .0001, MoEParameters)}
	path := filepath.Join(trialDir, "checkpoint.json")
	if err := writeJSON(path, c); err != nil {
		t.Fatal(err)
	}
	before, _ := os.ReadFile(path)
	r, err := Checkup(path)
	if err != nil {
		t.Fatal(err)
	}
	after, _ := os.ReadFile(path)
	if !bytes.Equal(before, after) {
		t.Fatal("checkpoint changed")
	}
	if len(r.Conditions) != 6 || len(r.Cases) != 530 || r.Conditions[0].Overall.Harmed != 0 || r.Conditions[0].Overall.Helped != 0 {
		t.Fatal("wrong condition counts")
	}
	for i, condition := range r.Conditions {
		var overall CheckupMetric
		for _, row := range r.Cases {
			overall = addCheckupMetric(overall, row.Predictions[0], row.Predictions[i])
			u, err := url.Parse(row.Predictions[i].DebuggerURL)
			if err != nil || u.Query().Get("program") != row.Program || u.Query().Get("checkpoint") != "checkpoint.json" {
				t.Fatal("broken replay link")
			}
		}
		if !reflect.DeepEqual(overall, condition.Overall) {
			t.Fatal("aggregate mismatch")
		}
		if condition.Overall.Correct != r.Conditions[0].Overall.Correct-condition.Overall.Harmed+condition.Overall.Helped {
			t.Fatal("paired accounting mismatch")
		}
		count := 0
		for _, m := range condition.Depths {
			count += m.Count
		}
		if count != 530 {
			t.Fatal("depth partition mismatch")
		}
	}
	depth, ops := checkupFeatures("((1&0)|(!1)).")
	if depth != 2 || !reflect.DeepEqual(ops, []string{"&", "|", "!"}) {
		t.Fatal("wrong expression features")
	}
	output := filepath.Join(dir, "report.json")
	if err := WriteCheckup(path, output); err != nil {
		t.Fatal(err)
	}
	if err := WriteCheckup(path, output); err == nil {
		t.Fatal("overwrote report")
	}
}
