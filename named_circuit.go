package main

import "fmt"

// This parser is for test labels and the wiring diagram, never neural inference.
type CircuitNode struct {
	ID       string   `json:"id"`
	Kind     string   `json:"kind"`
	Label    string   `json:"label"`
	Position int      `json:"position"`
	Inputs   []string `json:"inputs,omitempty"`
}
type NamedCircuit struct {
	Nodes []CircuitNode `json:"nodes"`
	Root  string        `json:"root"`
	Used  []int         `json:"used_inputs"`
}

func ParseNamedCircuit(program string, width int) (NamedCircuit, error) {
	c := NamedCircuit{}
	if width < 1 || width > 16 || len(program) > 4096 {
		return c, fmt.Errorf("invalid width or expression too long")
	}
	pos := 0
	seen := map[int]bool{}
	add := func(kind, label string, at int, inputs ...string) string {
		id := fmt.Sprintf("node-%d", len(c.Nodes))
		c.Nodes = append(c.Nodes, CircuitNode{id, kind, label, at, inputs})
		return id
	}
	expect := func(want byte) error {
		if pos >= len(program) || program[pos] != want {
			return fmt.Errorf("expected %c at byte %d", want, pos+1)
		}
		pos++
		return nil
	}
	var expression func() (string, error)
	expression = func() (string, error) {
		if pos >= len(program) {
			return "", fmt.Errorf("missing expression at byte %d", pos+1)
		}
		at, ch := pos, program[pos]
		pos++
		if ch == '0' || ch == '1' {
			return add("constant", string(ch), at), nil
		}
		if ch >= 'A' && ch <= 'P' {
			i := int(ch - 'A')
			if i >= width {
				return "", fmt.Errorf("input %c is outside register", ch)
			}
			id := "input-" + string(ch)
			if !seen[i] {
				seen[i] = true
				c.Nodes = append(c.Nodes, CircuitNode{id, "input", string(ch), at, nil})
			}
			return id, nil
		}
		if ch != '(' {
			return "", fmt.Errorf("expected bit, input name or ( at byte %d", at+1)
		}
		if pos < len(program) && program[pos] == '!' {
			pos++
			child, err := expression()
			if err != nil {
				return "", err
			}
			close := pos
			if err = expect(')'); err != nil {
				return "", err
			}
			return add("gate", "!", close, child), nil
		}
		left, err := expression()
		if err != nil {
			return "", err
		}
		if pos >= len(program) || (program[pos] != '&' && program[pos] != '|') {
			return "", fmt.Errorf("expected & or | at byte %d", pos+1)
		}
		op := program[pos]
		pos++
		right, err := expression()
		if err != nil {
			return "", err
		}
		close := pos
		if err = expect(')'); err != nil {
			return "", err
		}
		return add("gate", string(op), close, left, right), nil
	}
	root, err := expression()
	if err != nil {
		return c, err
	}
	if err = expect('.'); err != nil {
		return c, err
	}
	if pos != len(program) {
		return c, fmt.Errorf("trailing input at byte %d", pos+1)
	}
	c.Root = root
	for i := 0; i < width; i++ {
		if seen[i] {
			c.Used = append(c.Used, i)
		}
	}
	return c, nil
}

func (c NamedCircuit) Evaluate(register []int) (int, error) {
	values := map[string]int{}
	for _, n := range c.Nodes {
		v := 0
		switch n.Kind {
		case "input":
			i := int(n.Label[0] - 'A')
			if i >= len(register) || register[i] < 0 || register[i] > 1 {
				return 0, fmt.Errorf("missing or invalid input %s", n.Label)
			}
			v = register[i]
		case "constant":
			v = int(n.Label[0] - '0')
		case "gate":
			a := values[n.Inputs[0]]
			switch n.Label {
			case "!":
				v = 1 - a
			case "&":
				v = a & values[n.Inputs[1]]
			case "|":
				v = a | values[n.Inputs[1]]
			}
		}
		values[n.ID] = v
	}
	return values[c.Root], nil
}

func EvaluateNamed(program string, register []int) (int, error) {
	if err := validateRegister(register, len(register)); err != nil {
		return 0, err
	}
	c, err := ParseNamedCircuit(program, len(register))
	if err != nil {
		return 0, err
	}
	return c.Evaluate(register)
}
