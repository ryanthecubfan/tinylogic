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

// Independent iterative test oracle; not used by learned runtime or teacher.
func independentLogic(program string) int {
	stack := []byte{}
	for _, c := range []byte(program) {
		if c == '.' {
			continue
		}
		if c != ')' {
			stack = append(stack, c)
			continue
		}
		b := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		op := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		value := byte('0')
		if op == '!' {
			if b == '0' {
				value = '1'
			}
		} else {
			a := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if (op == '&' && a == '1' && b == '1') || (op == '|' && (a == '1' || b == '1')) {
				value = '1'
			}
		}
		if stack[len(stack)-1] != '(' {
			panic("independent oracle invalid grammar")
		}
		stack[len(stack)-1] = value
	}
	if len(stack) != 1 {
		panic("independent oracle incomplete expression")
	}
	return int(stack[0] - '0')
}

func exhaustiveLogicPrograms(maxOps int) []string {
	levels := make([][]string, maxOps+1)
	levels[0] = []string{"0", "1"}
	all := append([]string{}, levels[0]...)
	for n := 1; n <= maxOps; n++ {
		for _, a := range levels[n-1] {
			levels[n] = append(levels[n], "(!"+a+")")
		}
		for left := 0; left < n; left++ {
			for _, a := range levels[left] {
				for _, b := range levels[n-1-left] {
					for _, op := range []string{"&", "|"} {
						levels[n] = append(levels[n], "("+a+op+b+")")
					}
				}
			}
		}
		all = append(all, levels[n]...)
	}
	return all
}

func TestRunStackIndependentVerification(t *testing.T) {
	dir := os.Getenv("GODELQUARK_VERIFY_STACK")
	if dir == "" {
		t.Skip("explicit frozen stack verification")
	}
	programs := exhaustiveLogicPrograms(4)
	if len(programs) != 13802 {
		t.Fatal("wrong exhaustive grammar count")
	}
	for _, bit := range []string{"0", "1"} {
		p := bit
		for i := 0; i < 1364; i++ {
			p = "(!" + p + ")"
		}
		programs = append(programs, p)
		for _, op := range []string{"&", "|"} {
			p = bit
			for i := 0; i < 1023; i++ {
				p = "(" + p + op + bit + ")"
			}
			programs = append(programs, p)
		}
	}
	var fresh EvaluationSet
	raw, err := os.ReadFile(filepath.Join(dir, "final-evaluation.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(raw, &fresh); err != nil {
		t.Fatal(err)
	}
	for _, e := range fresh.Examples {
		if independentLogic(e.Program) != e.Targets[0] {
			t.Fatal("fresh oracle disagreement")
		}
	}
	results := []any{}
	for _, seed := range []int{1, 2, 3} {
		path := filepath.Join(dir, fmt.Sprintf("seed-%d", seed), "selected.json")
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		hash := sha256.Sum256(raw)
		var c NeuralStack
		if err = json.Unmarshal(raw, &c); err != nil {
			t.Fatal(err)
		}
		failures := []Failure{}
		for _, program := range programs {
			program += "."
			want := independentLogic(program)
			recursive, err := EvaluateSingle(program)
			if err != nil || recursive[0] != want {
				t.Fatal("independent oracle disagreement")
			}
			tr, err := c.Run(program, false)
			if err != nil || tr.Output != want {
				failures = append(failures, Failure{program, []int{want}, []int{tr.Output}})
			}
		}
		// Fresh table does not share any whole structural shape with old sets.
		localErrors, margin := stackLocalScore(&c, stackLessons())
		result := map[string]any{"seed": seed, "checkpoint_sha256": hex.EncodeToString(hash[:]), "exhaustive_up_to_4_ops": 13802, "near_input_limit": 6, "correct": len(programs) - len(failures), "count": len(programs), "failures": failures, "local_errors": localErrors, "minimum_local_margin": margin, "fresh_labels_crosschecked": len(fresh.Examples)}
		results = append(results, result)
		t.Logf("seed %d independent exhaustive/boundary check %d/%d", seed, len(programs)-len(failures), len(programs))
		after, err := os.ReadFile(path)
		if err != nil || sha256.Sum256(after) != hash {
			t.Fatal("checkpoint changed")
		}
	}
	data, err := json.MarshalIndent(map[string]any{"results": results, "note": "Independent iterative and recursive oracles agree; exhaustive valid expressions up to four operators plus six 4094-character boundary expressions. No training or model selection."}, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(filepath.Join(dir, "independent-verification.json"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = f.Write(data); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestIndependentOracle(t *testing.T) {
	for _, p := range []string{"(!(1&(!(1|0)))).", "((1|0)&(!1)).", "(!(!0))."} {
		y, err := EvaluateSingle(p)
		if err != nil || y[0] != independentLogic(p) {
			t.Fatal("oracle disagreement")
		}
	}
	if strings.Count(exhaustiveLogicPrograms(0)[0], "0") != 1 {
		t.Fatal("literal missing")
	}
}
