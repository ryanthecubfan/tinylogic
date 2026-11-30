package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const SingleProtocol = "boolean-single-v1"

// EvaluateSingle labels one parenthesized expression followed by a period.
// It does not insert characters or oracle features into the network input.
func EvaluateSingle(program string) ([]int, error) {
	if len(program) > 4096 {
		return nil, fmt.Errorf("program exceeds 4096-character limit")
	}
	p := parser{text: program}
	bit, err := p.expression()
	if err != nil {
		return nil, err
	}
	if err = p.expect('.'); err != nil {
		return nil, err
	}
	if p.pos != len(program) {
		return nil, fmt.Errorf("trailing characters at %d", p.pos)
	}
	return []int{bit}, nil
}

func SingleSample(seed int64, step int) Example {
	// Preserve the previous lesson thresholds, but never introduce multi-output
	// programs. This is NOT the separately proposed slower-curriculum experiment.
	mode := "nested"
	if step < 300 {
		mode = "copy"
	} else if step < 1800 {
		mode = "gates"
	}
	e := Sample(seed, step, mode)
	e.Program = strings.TrimSuffix(e.Program, ">.") + "."
	return e
}

// All assignments of these additional structures are frozen before trial 3.
// None occur in prior training or either earlier structural test group.
var freshSingleShapes = []string{
	"((?&?)|(?&?))", "((?|?)&(?|?))", "(!((!?)&?))", "(!(?|(!?)))",
	"((!(?&?))|?)", "(?&(!(?&?)))", "((!(!?))|?)", "(?|(!(!?)))",
	"((?&?)&(?|?))", "((?|?)|(?&?))",
}

func SingleEvaluation() EvaluationSet {
	e := EvaluationSet{Protocol: SingleProtocol, TrainShapes: append([]string(nil), trainShapes...)}
	for _, g := range []struct {
		name   string
		shapes []string
	}{
		{"development", trainShapes}, {"withheld_composition", novelShapes},
		{"deeper_nesting", deepShapes}, {"fresh_composition", freshSingleShapes},
	} {
		for _, shape := range g.shapes {
			for bits := 0; bits < 1<<strings.Count(shape, "?"); bits++ {
				program := instantiate(shape, bits) + "."
				y, err := EvaluateSingle(program)
				if err != nil {
					panic(err)
				}
				e.Examples = append(e.Examples, Example{program, y, g.name})
			}
		}
	}
	b, _ := json.Marshal(e)
	h := sha256.Sum256(b)
	e.Hash = hex.EncodeToString(h[:])
	return e
}

func EvaluationForMode(mode string) EvaluationSet {
	if mode == "single" {
		return SingleEvaluation()
	}
	return FrozenEvaluation()
}

// WriteSingleScore applies the frozen single-output evaluation to a fixed
// checkpoint. Older models receive their original >. terminator; no weights
// change, and no test result is used to pick a checkpoint here.
func WriteSingleScore(path, output string) error {
	return WriteScoreSet(path, output, SingleEvaluation())
}

func WriteScoreSet(path, output string, set EvaluationSet) error {
	trialDir := filepath.Dir(path)
	m := &Manager{dir: filepath.Dir(trialDir)}
	c, err := m.readCheckpoint(filepath.Base(trialDir), filepath.Base(path))
	if err != nil {
		return err
	}
	frozenHash := set.Hash
	if c.Config.Mode != "single" {
		for i := range set.Examples {
			set.Examples[i].Program = strings.TrimSuffix(set.Examples[i].Program, ".") + ">."
		}
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	h := sha256.Sum256(b)
	scores := ScoreModel(&Model{Weights: c.Weights}, set, true)
	report := map[string]any{"checkpoint": path, "checkpoint_sha256": hex.EncodeToString(h[:]), "trial_id": c.TrialID, "step": c.Step, "mode": c.Config.Mode, "evaluation_protocol": set.Protocol, "evaluation_sha256": frozenHash, "scores": scores, "note": "Fixed checkpoint; native dialect terminator preserved. See the pre-training plan for which groups were fresh at this experiment; previously inspected groups are exploratory."}
	b, err = json.MarshalIndent(report, "", "  ")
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
	for _, s := range scores {
		fmt.Printf("%s: %d/%d (%.2f%%)\n", s.Group, s.Correct, s.Count, 100*s.Accuracy)
	}
	return nil
}
