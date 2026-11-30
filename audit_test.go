package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestAuditReadOnlyDevelopment(t *testing.T) {
	dir := t.TempDir()
	set := FrozenEvaluation()
	c := Checkpoint{TrialID: "fixture", Protocol: Protocol, EvaluationHash: set.Hash, Weights: NewModel(1).Weights}
	tr := Trial{ID: "fixture", Protocol: Protocol, EvaluationHash: set.Hash, Snapshots: []Snapshot{{File: "minute-000.json"}}}
	if err := writeJSON(filepath.Join(dir, "summary.json"), tr); err != nil {
		t.Fatal(err)
	}
	if err := writeJSON(filepath.Join(dir, "minute-000.json"), c); err != nil {
		t.Fatal(err)
	}
	before, _ := os.ReadFile(filepath.Join(dir, "summary.json"))
	a, err := AuditTrial(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Checkpoints) != 1 || a.Best.Development.Group != "development" || a.Best.Development.Count != 78 {
		t.Fatalf("unexpected audit: %+v", a)
	}
	after, _ := os.ReadFile(filepath.Join(dir, "summary.json"))
	if !bytes.Equal(before, after) {
		t.Fatal("audit changed trial summary")
	}
	out := filepath.Join(dir, "audit.json")
	if err := WriteAudit(dir, out); err != nil {
		t.Fatal(err)
	}
	if err := WriteAudit(dir, out); err == nil {
		t.Fatal("overwrote existing report")
	}
	tr.Snapshots[0].File = "../outside.json"
	if err := writeJSON(filepath.Join(dir, "summary.json"), tr); err != nil {
		t.Fatal(err)
	}
	if _, err := AuditTrial(dir); err == nil {
		t.Fatal("accepted unsafe snapshot name")
	}
}
