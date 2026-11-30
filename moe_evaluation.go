package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math/rand"
	"strings"
)

func EvaluationForConfig(c Config) EvaluationSet {
	if c.Architecture == "moe" {
		return MoEEvaluation()
	}
	return EvaluationForMode(c.Mode)
}

// Generate 24 new structural families with exactly three or four operators.
// Freeze every leaf assignment; never choose cases using a model's answers.
func MoEEvaluation() EvaluationSet {
	e := SingleEvaluation()
	e.Protocol = "godelquark-moe-v1"
	excluded := map[string]bool{}
	for _, list := range [][]string{trainShapes, novelShapes, deepShapes, freshSingleShapes} {
		for _, s := range list {
			excluded[s] = true
		}
	}
	r := rand.New(rand.NewSource(240905))
	var shape func(int) string
	shape = func(n int) string {
		if n == 0 {
			return "?"
		}
		op := r.Intn(3)
		if op == 0 {
			return "(!" + shape(n-1) + ")"
		}
		left := r.Intn(n)
		symbol := "&"
		if op == 2 {
			symbol = "|"
		}
		return "(" + shape(left) + symbol + shape(n-1-left) + ")"
	}
	for count := 0; count < 24; {
		s := shape(3 + r.Intn(2))
		if excluded[s] {
			continue
		}
		excluded[s] = true
		count++
		for bits := 0; bits < 1<<strings.Count(s, "?"); bits++ {
			program := instantiate(s, bits) + "."
			y, err := EvaluateSingle(program)
			if err != nil {
				panic(err)
			}
			e.Examples = append(e.Examples, Example{program, y, "moe_unseen"})
		}
	}
	e.Hash = ""
	b, _ := json.Marshal(e)
	h := sha256.Sum256(b)
	e.Hash = hex.EncodeToString(h[:])
	return e
}
