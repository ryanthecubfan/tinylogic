package main

import "fmt"

// The oracle is used only to label examples. It supplies no state to the model.
type parser struct {
	text string
	pos  int
}

func Evaluate(program string) ([]int, error) {
	if len(program) > 4096 {
		return nil, fmt.Errorf("program exceeds 4096-character limit")
	}
	p := parser{text: program}
	var bits []int
	for p.pos < len(program) && program[p.pos] != '.' {
		if len(bits) == Outputs {
			return nil, fmt.Errorf("more than eight outputs")
		}
		bit, err := p.expression()
		if err != nil {
			return nil, err
		}
		if err = p.expect('>'); err != nil {
			return nil, err
		}
		bits = append(bits, bit)
	}
	if len(bits) == 0 {
		return nil, fmt.Errorf("at least one output required")
	}
	if err := p.expect('.'); err != nil {
		return nil, err
	}
	if p.pos != len(program) {
		return nil, fmt.Errorf("trailing characters at %d", p.pos)
	}
	return bits, nil
}

func (p *parser) expect(c byte) error {
	if p.pos >= len(p.text) || p.text[p.pos] != c {
		return fmt.Errorf("expected %q at %d", c, p.pos)
	}
	p.pos++
	return nil
}

func (p *parser) expression() (int, error) {
	if p.pos >= len(p.text) {
		return 0, fmt.Errorf("missing expression at %d", p.pos)
	}
	c := p.text[p.pos]
	p.pos++
	if c == '0' || c == '1' {
		return int(c - '0'), nil
	}
	if c != '(' {
		return 0, fmt.Errorf("expected bit or '(' at %d", p.pos-1)
	}
	if p.pos < len(p.text) && p.text[p.pos] == '!' {
		p.pos++
		v, err := p.expression()
		if err != nil {
			return 0, err
		}
		return 1 - v, p.expect(')')
	}
	a, err := p.expression()
	if err != nil {
		return 0, err
	}
	if p.pos >= len(p.text) {
		return 0, fmt.Errorf("missing gate")
	}
	op := p.text[p.pos]
	p.pos++
	if op != '&' && op != '|' {
		return 0, fmt.Errorf("expected '&' or '|' at %d", p.pos-1)
	}
	b, err := p.expression()
	if err != nil {
		return 0, err
	}
	v := a & b
	if op == '|' {
		v = a | b
	}
	return v, p.expect(')')
}
