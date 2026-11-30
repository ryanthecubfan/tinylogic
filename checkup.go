package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type CheckupMetric struct {
	Count                    int     `json:"count"`
	Correct                  int     `json:"correct"`
	Accuracy                 float64 `json:"accuracy"`
	Harmed                   int     `json:"harmed"`
	Helped                   int     `json:"helped"`
	Flips                    int     `json:"flips"`
	MeanLoss                 float64 `json:"mean_loss"`
	MeanAbsProbabilityChange float64 `json:"mean_abs_probability_change"`
}
type CheckupCondition struct {
	ID           string                   `json:"id"`
	Label        string                   `json:"label"`
	Intervention *Intervention            `json:"intervention,omitempty"`
	Overall      CheckupMetric            `json:"overall"`
	Groups       map[string]CheckupMetric `json:"groups"`
	Operators    map[string]CheckupMetric `json:"operators"`
	Depths       map[string]CheckupMetric `json:"depths"`
}
type CheckupPrediction struct {
	Bit         int     `json:"bit"`
	Probability float64 `json:"probability"`
	Correct     bool    `json:"correct"`
	Loss        float64 `json:"loss"`
	DebuggerURL string  `json:"debugger_url"`
}
type CheckupCase struct {
	Program     string              `json:"program"`
	Group       string              `json:"group"`
	Target      int                 `json:"target"`
	Depth       int                 `json:"depth"`
	Operators   []string            `json:"operators"`
	Predictions []CheckupPrediction `json:"predictions"`
}
type CheckupReport struct {
	Schema           string               `json:"schema"`
	TrialID          string               `json:"trial_id"`
	Checkpoint       string               `json:"checkpoint"`
	CheckpointSHA256 string               `json:"checkpoint_sha256"`
	EvaluationSHA256 string               `json:"evaluation_sha256"`
	Step             int                  `json:"step"`
	Note             string               `json:"note"`
	Conditions       []CheckupCondition   `json:"conditions"`
	Cases            []CheckupCase        `json:"cases"`
	MeanRouting      []float64            `json:"mean_routing"`
	RoutingBySymbol  map[string][]float64 `json:"routing_by_symbol"`
	SymbolCounts     map[string]int       `json:"symbol_counts"`
}

func checkupFeatures(program string) (int, []string) {
	depth, maxDepth := 0, 0
	for _, c := range program {
		if c == '(' {
			depth++
			if depth > maxDepth {
				maxDepth = depth
			}
		}
		if c == ')' {
			depth--
		}
	}
	ops := []string{}
	for _, op := range []string{"&", "|", "!"} {
		if strings.Contains(program, op) {
			ops = append(ops, op)
		}
	}
	if len(ops) == 0 {
		ops = append(ops, "literal")
	}
	return maxDepth, ops
}
func addCheckupMetric(m CheckupMetric, base, p CheckupPrediction) CheckupMetric {
	m.Count++
	if p.Correct {
		m.Correct++
	}
	if base.Correct && !p.Correct {
		m.Harmed++
	}
	if !base.Correct && p.Correct {
		m.Helped++
	}
	if base.Bit != p.Bit {
		m.Flips++
	}
	m.MeanLoss += (p.Loss - m.MeanLoss) / float64(m.Count)
	d := math.Abs(p.Probability - base.Probability)
	m.MeanAbsProbabilityChange += (d - m.MeanAbsProbabilityChange) / float64(m.Count)
	m.Accuracy = float64(m.Correct) / float64(m.Count)
	return m
}
func checkupLink(id, file, program string, v *Intervention) string {
	q := url.Values{"trial": {id}, "checkpoint": {file}, "program": {program}}
	if v != nil {
		q.Set("intervention", v.Mode)
		q.Set("expert", strconv.Itoa(v.Expert))
		q.Set("at", strconv.Itoa(v.At))
	}
	return "/?" + q.Encode()
}

// Checkup evaluates a fixed checkpoint. It does not create a Manager worker,
// alter optimizer state, select a checkpoint, or train any parameters.
func Checkup(path string) (CheckupReport, error) {
	report := CheckupReport{}
	id, file := filepath.Base(filepath.Dir(path)), filepath.Base(path)
	mgr := &Manager{dir: filepath.Dir(filepath.Dir(path))}
	c, err := mgr.readCheckpoint(id, file)
	if err != nil {
		return report, err
	}
	m := &Model{Weights: c.Weights}
	if !m.IsMoE() {
		return report, fmt.Errorf("expert checkup requires a MoE checkpoint")
	}
	set := EvaluationForConfig(c.Config)
	raw, err := os.ReadFile(path)
	if err != nil {
		return report, err
	}
	hash := sha256.Sum256(raw)
	report = CheckupReport{Schema: "godelquark.expert-checkup.v1", TrialID: id, Checkpoint: file, CheckpointSHA256: hex.EncodeToString(hash[:]), EvaluationSHA256: set.Hash, Step: c.Step,
		Note: "Exploratory checkup of already-inspected evaluation groups. All interventions apply at every character. Disable means remove an expert and renormalize surviving router probabilities. Operator-presence buckets overlap; nesting depth is maximum simultaneous parentheses. No retraining, causal semantic-role assignment, or checkpoint selection.", MeanRouting: make([]float64, Experts), RoutingBySymbol: map[string][]float64{}, SymbolCounts: map[string]int{}}
	report.Conditions = append(report.Conditions, CheckupCondition{ID: "normal", Label: "Normal routing"})
	for e := 0; e < Experts; e++ {
		report.Conditions = append(report.Conditions, CheckupCondition{ID: fmt.Sprintf("disable_%d", e), Label: fmt.Sprintf("Disable expert %d", e), Intervention: &Intervention{Mode: "disable", Expert: e, At: -1}})
	}
	report.Conditions = append(report.Conditions, CheckupCondition{ID: "uniform", Label: "Equal mixture", Intervention: &Intervention{Mode: "uniform", At: -1}})
	for i := range report.Conditions {
		report.Conditions[i].Groups = map[string]CheckupMetric{}
		report.Conditions[i].Operators = map[string]CheckupMetric{}
		report.Conditions[i].Depths = map[string]CheckupMetric{}
	}
	tokens := 0
	for _, e := range set.Examples {
		depth, ops := checkupFeatures(e.Program)
		row := CheckupCase{Program: e.Program, Group: e.Group, Target: e.Targets[0], Depth: depth, Operators: ops}
		for i := range report.Conditions {
			condition := &report.Conditions[i]
			p, err := m.forwardMoE(e.Program, condition.Intervention)
			if err != nil {
				return report, err
			}
			prediction := CheckupPrediction{Probability: p.Probabilities[0], Loss: Loss(p, e.Targets), DebuggerURL: checkupLink(id, file, e.Program, condition.Intervention)}
			if prediction.Probability >= .5 {
				prediction.Bit = 1
			}
			prediction.Correct = prediction.Bit == row.Target
			row.Predictions = append(row.Predictions, prediction)
			base := row.Predictions[0]
			condition.Overall = addCheckupMetric(condition.Overall, base, prediction)
			condition.Groups[e.Group] = addCheckupMetric(condition.Groups[e.Group], base, prediction)
			key := strconv.Itoa(depth)
			condition.Depths[key] = addCheckupMetric(condition.Depths[key], base, prediction)
			for _, op := range ops {
				condition.Operators[op] = addCheckupMetric(condition.Operators[op], base, prediction)
			}
			if i == 0 {
				for _, s := range p.Steps {
					tokens++
					report.SymbolCounts[s.Symbol]++
					if report.RoutingBySymbol[s.Symbol] == nil {
						report.RoutingBySymbol[s.Symbol] = make([]float64, Experts)
					}
					for j, r := range s.Routing {
						report.MeanRouting[j] += r
						report.RoutingBySymbol[s.Symbol][j] += r
					}
				}
			}
		}
		report.Cases = append(report.Cases, row)
	}
	for e := range report.MeanRouting {
		report.MeanRouting[e] /= float64(tokens)
	}
	for symbol, values := range report.RoutingBySymbol {
		for e := range values {
			values[e] /= float64(report.SymbolCounts[symbol])
		}
	}
	return report, nil
}

func WriteCheckup(path, output string) error {
	report, err := Checkup(path)
	if err != nil {
		return err
	}
	b, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(output, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	for _, c := range report.Conditions {
		fmt.Printf("%s: %d/%d (%.2f%%), harmed %d, helped %d\n", c.Label, c.Overall.Correct, c.Overall.Count, c.Overall.Accuracy*100, c.Overall.Harmed, c.Overall.Helped)
	}
	return nil
}
