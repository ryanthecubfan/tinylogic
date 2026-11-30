package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Independent predictive grammar recognizer. No learned model or teacher calls.
func independentlyValid(program string) bool {
	expect := []byte{'.', 'E'}
	pos := 0
	for len(expect) > 0 {
		next := expect[len(expect)-1]
		expect = expect[:len(expect)-1]
		if pos >= len(program) {
			return false
		}
		c := program[pos]
		switch next {
		case 'E':
			if c == '0' || c == '1' {
				pos++
				continue
			}
			if c != '(' {
				return false
			}
			pos++
			if pos < len(program) && program[pos] == '!' {
				pos++
				expect = append(expect, ')', 'E')
			} else {
				expect = append(expect, ')', 'E', 'O', 'E')
			}
		case 'O':
			if c != '&' && c != '|' {
				return false
			}
			pos++
		default:
			if c != next {
				return false
			}
			pos++
		}
	}
	return pos == len(program)
}

func TestIndependentInvalidRecognizer(t *testing.T) {
	for _, p := range []string{"", ".", "0.", "01.", "(1.", "(1&0).", "(!1).", "(!1&0).", "1..", "🙂.", "((1|0)&(!1))."} {
		_, err := EvaluateSingle(p)
		if independentlyValid(p) != (err == nil) {
			t.Fatalf("recognizer disagreement %q", p)
		}
	}
}

func TestRunRejectionVerification(t *testing.T) {
	stamp := os.Getenv("GODELQUARK_VERIFY_REJECTION")
	if stamp == "" {
		t.Skip("explicit frozen rejection verification")
	}
	root := "runs/iterations"
	protocolDir := filepath.Join(root, "rejection-protocol-"+stamp)
	raw, err := os.ReadFile(filepath.Join(protocolDir, "evaluation.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases []RejectionCase
	if err = json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		valid := independentlyValid(c.Program)
		if valid != c.Valid {
			t.Fatalf("independent grammar disagreement %q", c.Program)
		}
		if valid && independentLogic(c.Program) != c.Target {
			t.Fatal("independent value disagreement")
		}
	}
	// Cross-check earlier intermediate evaluation sets omitted from the main
	// deduplicated manifest.
	extra := []RejectionCase{}
	files, err := filepath.Glob(filepath.Join(root, "*", "*-evaluation.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		if strings.Contains(file, "rejection-protocol-") {
			continue
		}
		raw, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var set EvaluationSet
		if err = json.Unmarshal(raw, &set); err != nil {
			t.Fatal(err)
		}
		for _, e := range set.Examples {
			extra = append(extra, RejectionCase{e.Program, true, e.Targets[0], file})
		}
	}
	results := []any{}
	for _, mode := range []string{"finetune", "scratch"} {
		path := filepath.Join(root, "neural-stack-reject-"+mode+"-"+stamp, "seed-1", "selected.json")
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		h := sha256.Sum256(raw)
		var m RejectStack
		if err = json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		s := scoreRejection(&m, extra)
		if s.Correct != s.Count {
			t.Errorf("prior valid regression: %s", mode)
		}
		for _, p := range []string{"01.", "(1.", "1", "", "🙂", "0.x"} {
			tr, err := m.Run(p, true)
			if err != nil || !tr.Rejected || len(tr.Steps) == 0 || tr.Steps[len(tr.Steps)-1].Action != 12 {
				t.Fatalf("not learned rejection for %q", p)
			}
		}
		if _, err := m.Run(strings.Repeat("0", 4097), false); err == nil {
			t.Fatal("size safety limit absent")
		}
		if mode == "finetune" {
			inspection, err := InspectNeuralStack(path, "01.")
			if err != nil || !inspection.RejectCapable || !inspection.Trace.Rejected || inspection.ParameterCount != 3662 {
				t.Fatal("inspection wrong")
			}
			out := filepath.Join(filepath.Dir(path), "rejection-smoke-trace.json")
			if err := WriteStackTrace(path, "01.", out); err != nil {
				t.Fatal(err)
			}
			if err := WriteStackTrace(path, "01.", out); err == nil {
				t.Fatal("overwrote output")
			}
		}
		results = append(results, map[string]any{"mode": mode, "checkpoint_sha256": hex.EncodeToString(h[:]), "earlier_valid_sets": s, "manifest_labels_independently_verified": len(cases)})
		after, err := os.ReadFile(path)
		if err != nil || sha256.Sum256(after) != h {
			t.Fatal("new checkpoint changed")
		}
	}
	var verification struct {
		Results []struct {
			Seed int    `json:"seed"`
			Hash string `json:"checkpoint_sha256"`
		} `json:"results"`
	}
	original := "runs/iterations/neural-stack-20260905-215317"
	raw, err = os.ReadFile(filepath.Join(original, "independent-verification.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(raw, &verification); err != nil {
		t.Fatal(err)
	}
	for _, s := range verification.Results {
		raw, err := os.ReadFile(filepath.Join(original, fmt.Sprintf("seed-%d", s.Seed), "selected.json"))
		if err != nil {
			t.Fatal(err)
		}
		h := sha256.Sum256(raw)
		if hex.EncodeToString(h[:]) != s.Hash {
			t.Fatal("original changed")
		}
	}
	data, err := json.MarshalIndent(map[string]any{"results": results, "original_checkpoints_unchanged": true, "note": "Independent predictive grammar and iterative value oracles cross-check the frozen manifest. Runtime safety errors are not counted as learned rejection."}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(filepath.Join(protocolDir, "verification.json"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.Write(data); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	t.Logf("Verified %d labels, prior valid sets, and all original hashes", len(cases))
}
