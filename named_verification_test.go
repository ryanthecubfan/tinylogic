package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Independent label oracle, test-only. No inference code calls substitution.
func namedIndependent(program string, register []int) (int, error) {
	var text strings.Builder
	for _, c := range []byte(program) {
		if c >= 'A' && c <= 'P' {
			i := int(c - 'A')
			if i >= len(register) {
				return 0, fmt.Errorf("missing binding")
			}
			text.WriteByte(byte('0' + register[i]))
		} else {
			text.WriteByte(c)
		}
	}
	y, err := EvaluateSingle(text.String())
	if err != nil {
		return 0, err
	}
	if independentLogic(text.String()) != y[0] {
		return 0, fmt.Errorf("oracle disagreement")
	}
	return y[0], nil
}

func TestNamedHTTP(t *testing.T) {
	root := t.TempDir()
	trial := "neural-stack-named-fixture"
	dir := filepath.Join(root, "iterations", trial, "seed-1")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	m, _ := NewNamedStack(8, 1, nil)
	if err := writeJSON(filepath.Join(dir, "selected.json"), m); err != nil {
		t.Fatal(err)
	}
	manager, err := NewManager(root)
	if err != nil {
		t.Fatal(err)
	}
	h := handler(manager)
	post := func(path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1"+path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}
	base := `"trial":"` + trial + `","seed":1,"snapshot":"selected.json","program":"((A|B)&(!(A&B)))."`
	reg := `,"register":[1,0,0,0,0,0,0,0]`
	if rec := post("/api/stack", "{"+base+"}"); rec.Code != 400 {
		t.Fatal("missing register accepted", rec.Code)
	}
	if rec := post("/api/stack", "{"+base+reg+"}"); rec.Code != 200 {
		t.Fatal(rec.Body.String())
	}
	for _, full := range []bool{false, true} {
		rec := post("/api/named-table", "{"+base+reg+fmt.Sprintf(`,"all_register_bits":%t}`, full))
		if rec.Code != 200 {
			t.Fatal(rec.Body.String())
		}
		var table struct {
			Count int             `json:"count"`
			Rows  []NamedTableRow `json:"rows"`
		}
		if err := json.Unmarshal(rec.Body.Bytes(), &table); err != nil {
			t.Fatal(err)
		}
		want := 4
		if full {
			want = 256
		}
		if table.Count != want {
			t.Fatal("wrong table size", table.Count)
		}
		for _, row := range table.Rows {
			if row.Expected != row.Register[0]^row.Register[1] {
				t.Fatal("xor table oracle")
			}
		}
	}
	bad := strings.Replace(base, trial, "../escape", 1)
	if rec := post("/api/named-table", "{"+bad+reg+"}"); rec.Code != 400 {
		t.Fatal("path traversal accepted")
	}
}

func TestVerifyNamedExperiment(t *testing.T) {
	dir := os.Getenv("GODELQUARK_VERIFY_NAMED")
	if dir == "" {
		t.Skip("explicit named checkpoint audit")
	}
	path := filepath.Join(dir, "seed-1", "selected.json")
	m, err := ReadNamedStack(path)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	hash := fmt.Sprintf("%x", sha256.Sum256(raw))
	data, err := os.ReadFile(filepath.Join(dir, "evaluation.json"))
	if err != nil {
		t.Fatal(err)
	}
	var frozen []NamedCase
	if err = json.Unmarshal(data, &frozen); err != nil {
		t.Fatal(err)
	}
	for _, e := range frozen {
		reg, _ := ParseRegister(e.Register, 8)
		y, err := namedIndependent(e.Program, reg)
		if (err == nil) != e.Valid || e.Valid && y != e.Target {
			t.Fatal("independent named oracle mismatch", e.Program)
		}
	}
	rows := []NamedCase{}
	// Exhaustive up-to-two-operator expressions, all pairs of names, and all
	// used-bit assignments with two different settings of the other six bits.
	for a := 0; a < 8; a++ {
		for b := a + 1; b < 8; b++ {
			for _, p := range exhaustiveLogicPrograms(2) {
				program := strings.NewReplacer("0", string(byte('A'+a)), "1", string(byte('A'+b))).Replace(p) + "."
				for assignment := 0; assignment < 4; assignment++ {
					for _, unused := range []int{0, 255} {
						reg := registerAssignment(8, unused)
						reg[a] = assignment >> 1
						reg[b] = assignment & 1
						y, err := namedIndependent(program, reg)
						if err != nil {
							t.Fatal(err)
						}
						rows = append(rows, NamedCase{program, RegisterText(reg), y, true, "independent-exhaustive-aliases"})
					}
				}
			}
		}
	}
	for _, name := range []string{"A", "H"} {
		p := name
		for i := 0; i < 1364; i++ {
			p = "(!" + p + ")"
		}
		for _, bits := range []int{0, 1, 128, 255} {
			reg := registerAssignment(8, bits)
			y, err := namedIndependent(p+".", reg)
			if err != nil {
				t.Fatal(err)
			}
			rows = append(rows, NamedCase{p + ".", RegisterText(reg), y, true, "boundary-4094-bytes"})
		}
	}
	fs, independent := scoreNamed(m, frozen), scoreNamed(m, rows)
	if fs.Correct != fs.Count || independent.Correct != independent.Count {
		t.Fatalf("named audit failed frozen %d/%d independent %d/%d", fs.Correct, fs.Count, independent.Correct, independent.Count)
	}
	var preserved map[string]string
	b, err := os.ReadFile(filepath.Join(dir, "preserved.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(b, &preserved); err != nil {
		t.Fatal(err)
	}
	for p, want := range preserved {
		b, err := os.ReadFile(p)
		if err != nil || fmt.Sprintf("%x", sha256.Sum256(b)) != want {
			t.Fatal("preserved weights changed")
		}
	}
	if err = writeJSON(filepath.Join(dir, "verification.json"), map[string]any{"checkpoint_sha256": hash, "frozen_labels_crosschecked": len(frozen), "frozen_score": fs, "independent_score": independent, "original_checkpoints_unchanged": len(preserved), "note": "Independent alias, unused-bit and boundary tests; no training or checkpoint selection."}); err != nil {
		t.Fatal(err)
	}
	t.Logf("Named audit: frozen %d/%d independent %d/%d originals unchanged %d sha256 %s", fs.Correct, fs.Count, independent.Correct, independent.Count, len(preserved), hash)
}
