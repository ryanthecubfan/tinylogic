package main

import (
	"fmt"
	"net/http"
	"path/filepath"
	"strings"
)

type NamedTableRow struct {
	Register []int  `json:"register"`
	Output   int    `json:"output"`
	Expected int    `json:"expected"`
	Correct  bool   `json:"correct"`
	Rejected bool   `json:"rejected"`
	Error    string `json:"error,omitempty"`
}

func namedHandlers(mux *http.ServeMux, root string) {
	mux.HandleFunc("/api/named-table", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Trial    string `json:"trial"`
			Seed     int    `json:"seed"`
			Snapshot string `json:"snapshot"`
			Program  string `json:"program"`
			Register []int  `json:"register"`
			All      bool   `json:"all_register_bits"`
		}
		if err := body(r, &req); err != nil {
			respond(w, nil, err)
			return
		}
		if !safeName(req.Trial) || !strings.HasPrefix(req.Trial, "neural-stack-named-") || req.Seed < 1 || req.Seed > 3 || !safeName(req.Snapshot) {
			respond(w, nil, fmt.Errorf("invalid named checkpoint selection"))
			return
		}
		m, err := ReadNamedStack(filepath.Join(root, "iterations", req.Trial, fmt.Sprintf("seed-%d", req.Seed), req.Snapshot))
		if err != nil {
			respond(w, nil, err)
			return
		}
		if err = validateRegister(req.Register, m.Width); err != nil {
			respond(w, nil, err)
			return
		}
		c, err := ParseNamedCircuit(req.Program, m.Width)
		if err != nil {
			respond(w, nil, err)
			return
		}
		vary := append([]int{}, c.Used...)
		if req.All {
			vary = make([]int, m.Width)
			for i := range vary {
				vary[i] = i
			}
		}
		if len(vary) > 8 {
			respond(w, nil, fmt.Errorf("interactive truth tables are limited to 256 rows"))
			return
		}
		rows := make([]NamedTableRow, 0, 1<<len(vary))
		correct := 0
		for assignment := 0; assignment < 1<<len(vary); assignment++ {
			reg := append([]int{}, req.Register...)
			for i, index := range vary {
				reg[index] = (assignment >> (len(vary) - 1 - i)) & 1
			}
			tr, err := m.Run(req.Program, reg, false)
			expected, oracleErr := c.Evaluate(reg)
			if oracleErr != nil {
				respond(w, nil, oracleErr)
				return
			}
			row := NamedTableRow{Register: reg, Output: tr.Output, Expected: expected, Rejected: tr.Rejected, Correct: err == nil && !tr.Rejected && tr.Output == expected}
			if err != nil {
				row.Error = err.Error()
			}
			if row.Correct {
				correct++
			}
			rows = append(rows, row)
		}
		respond(w, map[string]any{"rows": rows, "correct": correct, "count": len(rows), "varied_inputs": vary, "note": "Expected values come from a separate exact checker; it never supplies the model output."}, nil)
	})
}
