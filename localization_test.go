package main

import (
	"bytes"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"
)

func TestCharacterProbeIndependent(t *testing.T) {
	m := NewMoE(7)
	before := copyValues(m.Weights)
	program := "(!(1&(!(1|0))))."
	base, err := m.forwardMoE(program, nil)
	if err != nil {
		t.Fatal(err)
	}
	row := LocalizationCase{Program: program, Target: 1, Baseline: CheckupPrediction{Probability: base.Probabilities[0]}}
	for at := len(program) - 1; at >= 0; at-- {
		p, err := probeCharacter(m, base, row, "fixture", "checkpoint.json", at)
		if err != nil {
			t.Fatal(err)
		}
		fresh := &Model{Weights: copyValues(before)}
		forward, err := fresh.forwardMoE(program, &Intervention{Mode: "disable", Expert: 2, At: at})
		if err != nil {
			t.Fatal(err)
		}
		if p.Prediction.Probability != forward.Probabilities[0] || p.Prediction.Loss != Loss(forward, []int{1}) {
			t.Fatal("not an independent probe")
		}
		for i := range forward.Steps {
			if i < at && !reflect.DeepEqual(base.Steps[i], forward.Steps[i]) {
				t.Fatal("changed before lesion")
			}
			if i == at && forward.Steps[i].Routing[2] != 0 {
				t.Fatal("expert not disabled")
			}
			if i != at && !reflect.DeepEqual(forward.Steps[i].Routing, forward.Steps[i].NaturalRouting) {
				t.Fatal("lesion leaked to another character")
			}
		}
		u, err := url.Parse(p.Prediction.DebuggerURL)
		if err != nil || u.Query().Get("at") != strconv.Itoa(at) || u.Query().Get("expert") != "2" || u.Query().Get("program") != program {
			t.Fatal("bad replay link")
		}
	}
	if !reflect.DeepEqual(before, m.Weights) {
		t.Fatal("weights changed")
	}
}

func TestLocalizationControls(t *testing.T) {
	rows := []LocalizationCase{
		{Program: "(1|0).", Target: 1, Cohort: "all_disabled_harmed"},
		{Program: "(1|1).", Target: 1, Cohort: "all_disabled_unaffected"},
		{Program: "(0|1).", Target: 1, Cohort: "all_disabled_unaffected"},
		{Program: "(1&0).", Target: 0, Cohort: "all_disabled_harmed"},
	}
	matchLocalizationControls(rows)
	if rows[0].MatchedControl != "(1|1)." || rows[0].MatchDistance != 1 || rows[3].MatchedControl != "" || rows[3].MatchDistance != -1 {
		t.Fatal("incorrect matching")
	}
}

func TestLocalizationSummary(t *testing.T) {
	base := CheckupPrediction{Bit: 1, Probability: .9, Correct: true}
	wrong := CheckupPrediction{Bit: 0, Probability: .2, Correct: false}
	rows := []LocalizationCase{{Cohort: "all_disabled_harmed", Baseline: base, Probes: []CharacterProbe{
		{Symbol: ")", Prediction: wrong}, {Symbol: ")", Prediction: wrong},
		{Symbol: "0", Prediction: wrong}, {Symbol: ".", Prediction: base},
	}}}
	c := summarizeLocalization(rows)["all_disabled_harmed"]
	if c.Cases != 1 || c.CasesWithAnyFlip != 1 || c.CasesWithClosingFlip != 1 || c.CasesWithOtherFlip != 1 || c.CasesWithPeriodFlip != 0 {
		t.Fatal("case counts must not double-count multiple lesions")
	}
	if c.BySymbol[")"].Count != 2 || c.BySymbol[")"].Harmed != 2 || c.BySymbol["."].Correct != 1 {
		t.Fatal("symbol counts must count individual probe opportunities")
	}
}

func TestExpertLocalization(t *testing.T) {
	dir := t.TempDir()
	trialDir := filepath.Join(dir, "trial-fixture")
	if err := os.Mkdir(trialDir, 0755); err != nil {
		t.Fatal(err)
	}
	set := MoEEvaluation()
	c := Checkpoint{Schema: "tiny-logic.checkpoint.v1", TrialID: "trial-fixture", Config: Config{Architecture: "moe", Seed: 1, Rate: .0001, Optimizer: "adam", Mode: "single", MaxSeconds: 1, MaxSteps: 1}, Protocol: set.Protocol, EvaluationHash: set.Hash, Weights: NewMoE(1).Weights, Optimizer: OptimizerForSize("adam", .0001, MoEParameters)}
	path := filepath.Join(trialDir, "checkpoint.json")
	if err := writeJSON(path, c); err != nil {
		t.Fatal(err)
	}
	before, _ := os.ReadFile(path)
	r, err := LocalizeExpertTwo(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Cases) != 62 || r.Expert != 2 || r.Depth != 4 {
		t.Fatal("wrong population")
	}
	for _, row := range r.Cases {
		if len(row.Probes) != len(row.Program) {
			t.Fatal("missing characters")
		}
		for i, p := range row.Probes {
			if p.At != i || p.Symbol != string(row.Program[i]) || p.Prediction.Correct != (p.Prediction.Bit == row.Target) {
				t.Fatal("wrong per-character record")
			}
		}
	}
	if !reflect.DeepEqual(r.Cohorts, summarizeLocalization(r.Cases)) {
		t.Fatal("wrong aggregates")
	}
	count := 0
	for _, cohort := range r.Cohorts {
		count += cohort.Cases
	}
	if count != 62 {
		t.Fatal("cohorts not exhaustive")
	}
	after, _ := os.ReadFile(path)
	if !bytes.Equal(before, after) {
		t.Fatal("checkpoint changed")
	}
	out := filepath.Join(dir, "result.json")
	if err := WriteLocalization(path, out); err != nil {
		t.Fatal(err)
	}
	before, _ = os.ReadFile(out)
	if err := WriteLocalization(path, out); err == nil {
		t.Fatal("report overwritten")
	}
	after, _ = os.ReadFile(out)
	if !bytes.Equal(before, after) {
		t.Fatal("existing report changed")
	}
}
