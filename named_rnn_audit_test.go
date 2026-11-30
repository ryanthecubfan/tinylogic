package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestVerifyNamedRNN(t *testing.T) {
	root := os.Getenv("GODELQUARK_VERIFY_NAMED_RNN")
	if root == "" {
		t.Skip("explicit frozen named RNN audit")
	}
	read := func(name string, v any) []byte {
		raw, err := os.ReadFile(filepath.Join(root, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, v); err != nil {
			t.Fatal(err)
		}
		return raw
	}
	var cfg struct {
		Composition bool              `json:"composition"`
		Parents     map[string]string `json:"parents"`
		Hash        string            `json:"dataset_sha256"`
	}
	read("config.json", &cfg)
	var d namedFinalData
	raw := read("datasets.json", &d)
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != cfg.Hash {
		t.Fatal("dataset hash mismatch")
	}
	expected := namedFinalDatasets()
	if cfg.Composition {
		expected = namedRNNCompositionData()
	}
	if !reflect.DeepEqual(d, expected) {
		t.Fatal("frozen dataset differs from protocol")
	}
	labels := 0
	for _, pool := range [][]NamedCase{d.Training[1], d.HeldOut[1], d.Composition} {
		for _, e := range pool {
			reg, _ := ParseRegister(e.Register, 8)
			y, err := namedIndependent(e.Program, reg)
			if err != nil || y != e.Target {
				t.Fatal("label mismatch")
			}
			labels++
		}
	}
	var stored map[string]struct {
		Training    map[string]namedRNNScore `json:"training"`
		Validation  map[string]namedRNNScore `json:"validation"`
		Composition map[string]namedRNNScore `json:"composition"`
		Hash        string                   `json:"selected_sha256"`
	}
	read("results.json", &stored)
	hashes := map[string]string{}
	for seed := 1; seed <= 2; seed++ {
		var initial NamedRNN
		read(fmt.Sprintf("seed-%d/minute-000.json", seed), &initial)
		want := NewNamedRNN(64, int64(seed))
		if cfg.Composition {
			found := false
			for p, hash := range cfg.Parents {
				if !strings.HasSuffix(p, fmt.Sprintf("/seed-%d/selected.json", seed)) {
					continue
				}
				raw, err := os.ReadFile(p)
				if err != nil || fmt.Sprintf("%x", sha256.Sum256(raw)) != hash {
					t.Fatal("parent hash mismatch")
				}
				if err := json.Unmarshal(raw, want); err != nil {
					t.Fatal(err)
				}
				found = true
			}
			if !found {
				t.Fatal("missing named parent")
			}
		}
		if !reflect.DeepEqual(initial.Weights, want.Weights) {
			t.Fatal("initial lineage mismatch")
		}
		var m NamedRNN
		raw := read(fmt.Sprintf("seed-%d/selected.json", seed), &m)
		if err := m.validate(); err != nil {
			t.Fatal(err)
		}
		hash := fmt.Sprintf("%x", sha256.Sum256(raw))
		key := fmt.Sprint(seed)
		if hash != stored[key].Hash {
			t.Fatal("selected hash mismatch")
		}
		hashes[key] = hash
		if !reflect.DeepEqual([]map[string]namedRNNScore{namedRNNScores(&m, d.Training[1]), namedRNNScores(&m, d.HeldOut[1]), namedRNNScores(&m, d.Composition)}, []map[string]namedRNNScore{stored[key].Training, stored[key].Validation, stored[key].Composition}) {
			t.Fatal("frozen scores do not reproduce", seed)
		}
	}
	var preserved map[string]string
	read("preserved.json", &preserved)
	for p, want := range preserved {
		raw, err := os.ReadFile(p)
		if err != nil || fmt.Sprintf("%x", sha256.Sum256(raw)) != want {
			t.Fatal("prior weights changed", p)
		}
	}
	baselines := map[string]map[string]int{}
	groups := map[string][]NamedCase{"all": d.Composition}
	for _, e := range d.Composition {
		groups[e.Group] = append(groups[e.Group], e)
	}
	for group, rows := range groups {
		ones := 0
		for _, e := range rows {
			ones += e.Target
		}
		baselines[group] = map[string]int{"count": len(rows), "always_one_correct": ones, "always_zero_correct": len(rows) - ones}
	}
	if err := writeJSON(filepath.Join(root, "verification.json"), map[string]any{"independent_labels": labels, "initializations_verified": 2, "warm_start": cfg.Composition, "scores_reproduced": true, "prior_checkpoints_unchanged": len(preserved), "selected_sha256": hashes, "composition_baselines": baselines}); err != nil {
		t.Fatal(err)
	}
	t.Logf("Verified %d labels, two model lineages, frozen scores, %d unchanged checkpoints", labels, len(preserved))
}

func TestVerifyNamedRNNReplay(t *testing.T) {
	root, parent := os.Getenv("GODELQUARK_VERIFY_NAMED_RNN"), os.Getenv("GODELQUARK_RNN_REPLAY_PARENT")
	if root == "" || parent == "" {
		t.Skip("explicit frozen RNN replay audit")
	}
	for seed := 1; seed <= 2; seed++ {
		name := fmt.Sprintf("seed-%d/step-015000.json", seed)
		var a, b struct {
			NamedRNN
			Optimizer Optimizer `json:"optimizer"`
		}
		for _, x := range []struct {
			Root   string
			Target any
		}{{parent, &a}, {root, &b}} {
			raw, err := os.ReadFile(filepath.Join(x.Root, name))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, x.Target); err != nil {
				t.Fatal(err)
			}
		}
		if !reflect.DeepEqual(a, b) {
			t.Fatal("pre-annealing numerical trajectory mismatch", seed)
		}
	}
	if err := writeJSON(filepath.Join(root, "replay-verified.json"), map[string]any{"parent": parent, "seeds": []int{1, 2}, "update": 15000, "weights_and_optimizer_identical": true}); err != nil {
		t.Fatal(err)
	}
	t.Log("Both numerical trajectories reproduce exactly through update 15000 before annealing")
}

func TestNamedRNNFullPrimitiveAudit(t *testing.T) {
	root := os.Getenv("GODELQUARK_VERIFY_NAMED_RNN")
	if root == "" {
		t.Skip("explicit complete primitive-domain audit")
	}
	var rows []NamedCase
	for v := 0; v < 256; v++ {
		reg := registerAssignment(8, v)
		text := RegisterText(reg)
		for i := 0; i < 8; i++ {
			rows = append(rows, NamedCase{fmt.Sprintf("%c.", 'A'+i), text, reg[i], true, "lookup"}, NamedCase{fmt.Sprintf("(!%c).", 'A'+i), text, 1 - reg[i], true, "not"})
			for j := 0; j < 8; j++ {
				rows = append(rows, NamedCase{fmt.Sprintf("(%c&%c).", 'A'+i, 'A'+j), text, reg[i] & reg[j], true, "and"}, NamedCase{fmt.Sprintf("(%c|%c).", 'A'+i, 'A'+j), text, reg[i] | reg[j], true, "or"})
			}
		}
	}
	for _, e := range rows {
		reg, _ := ParseRegister(e.Register, 8)
		y, err := namedIndependent(e.Program, reg)
		if err != nil || y != e.Target {
			t.Fatal("full primitive oracle mismatch")
		}
	}
	results := map[string]any{}
	for seed := 1; seed <= 2; seed++ {
		raw, err := os.ReadFile(filepath.Join(root, fmt.Sprintf("seed-%d/selected.json", seed)))
		if err != nil {
			t.Fatal(err)
		}
		var m NamedRNN
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		results[fmt.Sprint(seed)] = namedRNNScores(&m, rows)
	}
	if err := writeJSON(filepath.Join(root, "full-primitive-audit.json"), map[string]any{"count": len(rows), "coverage": "all A-H names; all 64 ordered pairs including repeats; all 256 registers; includes training cases", "models": results}); err != nil {
		t.Fatal(err)
	}
	t.Logf("Checked all %d primitive-domain cases per model", len(rows))
}
