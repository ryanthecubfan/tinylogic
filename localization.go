package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
)

type CharacterProbe struct {
	At                 int               `json:"at"`
	Symbol             string            `json:"symbol"`
	Prediction         CheckupPrediction `json:"prediction"`
	ProbabilityDelta   float64           `json:"probability_delta"`
	NaturalExpertShare float64           `json:"natural_expert_share"`
	LocalMemoryL2      float64           `json:"local_memory_l2"`
	FinalMemoryL2      float64           `json:"final_memory_l2"`
}

type LocalizationCase struct {
	Program        string            `json:"program"`
	Group          string            `json:"group"`
	Target         int               `json:"target"`
	Cohort         string            `json:"cohort"`
	Baseline       CheckupPrediction `json:"baseline"`
	AllDisabled    CheckupPrediction `json:"all_disabled"`
	MatchedControl string            `json:"matched_control,omitempty"`
	MatchDistance  int               `json:"match_distance"`
	Probes         []CharacterProbe  `json:"probes"`
}

type LocalizationCohort struct {
	Cases                int                      `json:"cases"`
	CasesWithAnyFlip     int                      `json:"cases_with_any_flip"`
	CasesWithClosingFlip int                      `json:"cases_with_closing_flip"`
	CasesWithPeriodFlip  int                      `json:"cases_with_period_flip"`
	CasesWithOtherFlip   int                      `json:"cases_with_other_flip"`
	BySymbol             map[string]CheckupMetric `json:"by_symbol"`
}

type LocalizationReport struct {
	Schema           string                        `json:"schema"`
	TrialID          string                        `json:"trial_id"`
	Checkpoint       string                        `json:"checkpoint"`
	CheckpointSHA256 string                        `json:"checkpoint_sha256"`
	EvaluationSHA256 string                        `json:"evaluation_sha256"`
	Step             int                           `json:"step"`
	Expert           int                           `json:"expert"`
	Depth            int                           `json:"depth"`
	Note             string                        `json:"note"`
	Cohorts          map[string]LocalizationCohort `json:"cohorts"`
	Cases            []LocalizationCase            `json:"cases"`
}

func memoryDistance(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		d := a[i] - b[i]
		sum += d * d
	}
	return math.Sqrt(sum)
}

func localizationShape(program string) string {
	return strings.NewReplacer("0", "?", "1", "?").Replace(program)
}

// Each probe is a fresh forward pass, not a continuation of the previous lesion.
func probeCharacter(m *Model, base ForwardPass, row LocalizationCase, id, file string, at int) (CharacterProbe, error) {
	v := &Intervention{Mode: "disable", Expert: 2, At: at}
	p, err := m.forwardMoE(row.Program, v)
	if err != nil {
		return CharacterProbe{}, err
	}
	pred := CheckupPrediction{Probability: p.Probabilities[0], Loss: Loss(p, []int{row.Target}), DebuggerURL: checkupLink(id, file, row.Program, v)}
	if pred.Probability >= .5 {
		pred.Bit = 1
	}
	pred.Correct = pred.Bit == row.Target
	last := len(p.Steps) - 1
	return CharacterProbe{At: at, Symbol: string(row.Program[at]), Prediction: pred,
		ProbabilityDelta:   pred.Probability - row.Baseline.Probability,
		NaturalExpertShare: base.Steps[at].Routing[2],
		LocalMemoryL2:      memoryDistance(base.Steps[at].After, p.Steps[at].After),
		FinalMemoryL2:      memoryDistance(base.Steps[last].After, p.Steps[last].After)}, nil
}

func summarizeLocalization(rows []LocalizationCase) map[string]LocalizationCohort {
	cohorts := map[string]LocalizationCohort{}
	for _, row := range rows {
		c := cohorts[row.Cohort]
		c.Cases++
		if c.BySymbol == nil {
			c.BySymbol = map[string]CheckupMetric{}
		}
		any, closing, period, other := false, false, false, false
		for _, p := range row.Probes {
			c.BySymbol[p.Symbol] = addCheckupMetric(c.BySymbol[p.Symbol], row.Baseline, p.Prediction)
			if p.Prediction.Bit != row.Baseline.Bit {
				any = true
				switch p.Symbol {
				case ")":
					closing = true
				case ".":
					period = true
				default:
					other = true
				}
			}
		}
		if any {
			c.CasesWithAnyFlip++
		}
		if closing {
			c.CasesWithClosingFlip++
		}
		if period {
			c.CasesWithPeriodFlip++
		}
		if other {
			c.CasesWithOtherFlip++
		}
		cohorts[row.Cohort] = c
	}
	return cohorts
}

func matchLocalizationControls(rows []LocalizationCase) {
	for i := range rows {
		row := &rows[i]
		row.MatchDistance = -1
		if row.Cohort != "all_disabled_harmed" {
			continue
		}
		for _, control := range rows {
			if control.Cohort != "all_disabled_unaffected" || row.Target != control.Target || localizationShape(row.Program) != localizationShape(control.Program) {
				continue
			}
			distance := 0
			for j := range row.Program {
				if row.Program[j] != control.Program[j] {
					distance++
				}
			}
			if row.MatchDistance < 0 || distance < row.MatchDistance || (distance == row.MatchDistance && control.Program < row.MatchedControl) {
				row.MatchDistance, row.MatchedControl = distance, control.Program
			}
		}
	}
}

func LocalizeExpertTwo(path string) (LocalizationReport, error) {
	report := LocalizationReport{}
	checkup, err := Checkup(path)
	if err != nil {
		return report, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return report, err
	}
	hash := sha256.Sum256(raw)
	if hex.EncodeToString(hash[:]) != checkup.CheckpointSHA256 {
		return report, fmt.Errorf("checkpoint changed during analysis")
	}
	var checkpoint Checkpoint
	if err := json.Unmarshal(raw, &checkpoint); err != nil {
		return report, err
	}
	m := &Model{Weights: checkpoint.Weights}
	report = LocalizationReport{Schema: "godelquark.expert-localization.v1", TrialID: checkup.TrialID, Checkpoint: checkup.Checkpoint, CheckpointSHA256: checkup.CheckpointSHA256, EvaluationSHA256: checkup.EvaluationSHA256, Step: checkup.Step, Expert: 2, Depth: 4,
		Note: "All existing depth-4 examples. Independent, single-character expert-2 removals; identical weights and zero initial memory per probe. Cohorts derive from baseline/all-character removal. Matched controls require identical syntax shape and target, minimum bit distance then lexical order; -1 means no match. No training. Previously inspected examples: exploratory localization, not semantic-role proof or fresh generalization evidence."}
	for _, original := range checkup.Cases {
		if original.Depth != report.Depth {
			continue
		}
		row := LocalizationCase{Program: original.Program, Group: original.Group, Target: original.Target, Baseline: original.Predictions[0], AllDisabled: original.Predictions[3], Cohort: "baseline_wrong", MatchDistance: -1}
		if row.Baseline.Correct {
			row.Cohort = "all_disabled_unaffected"
			if !row.AllDisabled.Correct {
				row.Cohort = "all_disabled_harmed"
			}
		}
		base, err := m.forwardMoE(row.Program, nil)
		if err != nil {
			return report, err
		}
		for at := range row.Program {
			probe, err := probeCharacter(m, base, row, report.TrialID, report.Checkpoint, at)
			if err != nil {
				return report, err
			}
			row.Probes = append(row.Probes, probe)
		}
		report.Cases = append(report.Cases, row)
	}
	matchLocalizationControls(report.Cases)
	report.Cohorts = summarizeLocalization(report.Cases)
	after, err := os.ReadFile(path)
	if err != nil {
		return report, err
	}
	if sha256.Sum256(after) != hash {
		return report, fmt.Errorf("checkpoint changed during analysis")
	}
	return report, nil
}

func WriteLocalization(path, output string) error {
	report, err := LocalizeExpertTwo(path)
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
	for _, name := range []string{"all_disabled_harmed", "all_disabled_unaffected", "baseline_wrong"} {
		c := report.Cohorts[name]
		fmt.Printf("%s: %d cases; single-character flip in %d, closing parenthesis %d, period %d, other %d\n", name, c.Cases, c.CasesWithAnyFlip, c.CasesWithClosingFlip, c.CasesWithPeriodFlip, c.CasesWithOtherFlip)
	}
	return nil
}
