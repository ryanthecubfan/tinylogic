package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand"
	"strings"
)

const Protocol = "boolean-v1"

// Shapes are fixed before trials. '?' is a bit placeholder, never a model input.
var trainShapes = []string{"?", "(!?)", "(?&?)", "(?|?)", "(!(!?))", "((!?)&?)", "(?&(!?))", "((!?)|?)", "(?|(!?))", "((?&?)&?)", "(?&(?&?))", "((?|?)|?)", "(?|(?|?))", "((?&?)|?)", "(?&(?|?))"}
var novelShapes = []string{"(!(?&?))", "(!(?|?))", "((?|?)&?)", "(?|(?&?))"}
var deepShapes = []string{"(!(!(!?)))", "(?&(!(?|?)))", "((?&?)|((!?)&?))", "((?&(?|?))&(!?))", "(!((?&?)|(?&?)))"}

type Example struct {
	Program string `json:"program"`
	Targets []int  `json:"targets"`
	Group   string `json:"group"`
}
type EvaluationSet struct {
	Protocol       string    `json:"protocol"`
	TrainShapes    []string  `json:"training_shapes"`
	ReservedShapes []string  `json:"reserved_shapes,omitempty"`
	Examples       []Example `json:"examples"`
	Hash           string    `json:"sha256"`
}

func instantiate(shape string, bits int) string {
	var b strings.Builder
	n := 0
	for _, c := range shape {
		if c == '?' {
			b.WriteByte(byte('0' + ((bits >> n) & 1)))
			n++
		} else {
			b.WriteRune(c)
		}
	}
	return b.String()
}

func FrozenEvaluation() EvaluationSet {
	e := EvaluationSet{Protocol: Protocol, TrainShapes: trainShapes}
	for _, g := range []struct {
		name   string
		shapes []string
	}{{"development", trainShapes}, {"withheld_composition", novelShapes}, {"deeper_nesting", deepShapes}} {
		for _, s := range g.shapes {
			for bits := 0; bits < 1<<strings.Count(s, "?"); bits++ {
				p := instantiate(s, bits) + ">."
				y, _ := Evaluate(p)
				e.Examples = append(e.Examples, Example{p, y, g.name})
			}
		}
	}
	// Multi-output evaluation uses known expressions with every bit assignment
	// for two outputs, and a deterministic eight-output stress set.
	for i := 0; i < 16; i++ {
		p := instantiate("(?&?)", i) + ">" + instantiate("(?|?)", i>>2) + ">."
		y, _ := Evaluate(p)
		e.Examples = append(e.Examples, Example{p, y, "multiple_outputs"})
	}
	for i := 0; i < 32; i++ {
		p := ""
		for j := 0; j < 8; j++ {
			p += instantiate(trainShapes[1+j%3], (i+j)%4) + ">"
		}
		p += "."
		y, _ := Evaluate(p)
		e.Examples = append(e.Examples, Example{p, y, "eight_outputs"})
	}
	encoded, _ := json.Marshal(e)
	hash := sha256.Sum256(encoded)
	e.Hash = hex.EncodeToString(hash[:])
	return e
}

func Sample(seed int64, step int, mode string) Example {
	if mode == "single" {
		return SingleSample(seed, step)
	}
	// Counter-based seeding makes checkpoint resume exact without opaque RNG state.
	r := rand.New(rand.NewSource(seed + int64(step)*7919))
	stage := mode
	if mode == "curriculum" {
		switch {
		case step < 300:
			stage = "copy"
		case step < 1800:
			stage = "gates"
		case step < 6000:
			stage = "nested"
		default:
			stage = "multiple"
		}
	}
	shapes := trainShapes
	switch stage {
	case "copy":
		shapes = trainShapes[:1]
	case "gates":
		shapes = trainShapes[:4]
	}
	count := 1
	if stage == "multiple" {
		count = 1 + r.Intn(3)
		if r.Intn(8) == 0 {
			count = 4 + r.Intn(5)
		}
	}
	p := ""
	for j := 0; j < count; j++ {
		s := shapes[r.Intn(len(shapes))]
		p += instantiate(s, r.Intn(1<<strings.Count(s, "?"))) + ">"
	}
	p += "."
	target, err := Evaluate(p)
	if err != nil {
		panic(fmt.Sprintf("invalid generated example: %v", err))
	}
	return Example{p, target, stage}
}

type Failure struct {
	Program    string `json:"program"`
	Target     []int  `json:"target"`
	Prediction []int  `json:"prediction"`
}
type Score struct {
	Group        string    `json:"group"`
	Count        int       `json:"count"`
	Bits         int       `json:"bits"`
	Correct      int       `json:"correct"`
	CorrectBits  int       `json:"correct_bits"`
	Loss         float64   `json:"loss"`
	Accuracy     float64   `json:"exact_accuracy"`
	BitAccuracy  float64   `json:"bit_accuracy"`
	ZeroAccuracy float64   `json:"all_zero_exact_accuracy"`
	Failures     []Failure `json:"failures"`
}

func ScoreModel(m *Model, set EvaluationSet, heldout bool) []Score {
	var result []Score
	for _, group := range []string{"development", "withheld_composition", "deeper_nesting", "multiple_outputs", "eight_outputs", "fresh_composition", "moe_unseen"} {
		if !heldout && group != "development" {
			continue
		}
		s := Score{Group: group, Failures: []Failure{}}
		zeros := 0
		for _, e := range set.Examples {
			if e.Group != group {
				continue
			}
			p, _ := m.Forward(e.Program)
			s.Count++
			s.Bits += len(e.Targets)
			s.Loss += Loss(p, e.Targets)
			correct, allZero := true, true
			pred := make([]int, len(e.Targets))
			for k, y := range e.Targets {
				if p.Probabilities[k] >= 0.5 {
					pred[k] = 1
				}
				if pred[k] == y {
					s.CorrectBits++
				} else {
					correct = false
				}
				if y != 0 {
					allZero = false
				}
			}
			if correct {
				s.Correct++
			} else if len(s.Failures) < 6 {
				s.Failures = append(s.Failures, Failure{e.Program, e.Targets, pred})
			}
			if allZero {
				zeros++
			}
		}
		if s.Count > 0 {
			s.Loss /= float64(s.Count)
			s.Accuracy = float64(s.Correct) / float64(s.Count)
			s.BitAccuracy = float64(s.CorrectBits) / float64(s.Bits)
			s.ZeroAccuracy = float64(zeros) / float64(s.Count)
		}
		if s.Count > 0 {
			result = append(result, s)
		}
	}
	return result
}
