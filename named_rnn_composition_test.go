package main

import (
	"fmt"
	"math/bits"
	"math/rand"
	"sort"
	"strings"
	"testing"
)

func namedStructure(program string) string {
	var b strings.Builder
	for _, c := range program {
		if c >= 'A' && c <= 'H' || c == '0' || c == '1' {
			b.WriteByte('?')
		} else if c != '.' {
			b.WriteRune(c)
		}
	}
	return b.String()
}

func namedRNNCompositionData() namedFinalData {
	base := namedFinalDatasets()
	var d namedFinalData
	for stage := 0; stage < 2; stage++ {
		d.Training[stage] = append(d.Training[stage], base.Training[1]...)
		d.HeldOut[stage] = append(d.HeldOut[stage], base.HeldOut[1]...)
	}
	excluded := map[string]bool{}
	two := map[string]bool{}
	for _, p := range exhaustiveLogicPrograms(2) {
		if strings.Count(p, "&")+strings.Count(p, "|")+strings.Count(p, "!") == 2 {
			two[namedStructure(p)] = true
		}
	}
	shapes := []string{}
	for p := range two {
		shapes = append(shapes, p)
	}
	sort.Strings(shapes)
	r := rand.New(rand.NewSource(102001))
	instantiate := func(shape string) string {
		var b strings.Builder
		for _, c := range shape {
			if c == '?' {
				b.WriteByte(byte('A' + r.Intn(8)))
			} else {
				b.WriteRune(c)
			}
		}
		return b.String() + "."
	}
	programs := map[string]bool{}
	addTraining := func(shape, group string, first int) {
		excluded[shape] = true
		for variant := 0; variant < 4; variant++ {
			p := instantiate(shape)
			if programs[p] {
				continue
			}
			programs[p] = true
			c, err := ParseNamedCircuit(p, 8)
			if err != nil {
				panic(err)
			}
			for v := 0; v < 256; v++ {
				reg := registerAssignment(8, v)
				y, err := c.Evaluate(reg)
				if err != nil {
					panic(err)
				}
				e := NamedCase{p, RegisterText(reg), y, true, group}
				for stage := first; stage < 2; stage++ {
					if bits.OnesCount8(uint8(v))%2 == 0 {
						d.Training[stage] = append(d.Training[stage], e)
					} else {
						d.HeldOut[stage] = append(d.HeldOut[stage], e)
					}
				}
			}
		}
	}
	for _, s := range shapes {
		addTraining(s, "nested2", 0)
	}
	// Previously inspected shapes cannot be labeled fresh confirmation evidence.
	for _, e := range base.Composition {
		excluded[namedStructure(e.Program)] = true
	}
	for i := 0; i < 16; {
		s := randomLogicShape(r, 3+i%2)
		if excluded[s] {
			continue
		}
		addTraining(s, "nested34", 1)
		i++
	}
	r = rand.New(rand.NewSource(102002))
	for i := 0; i < 32; {
		ops := 3 + i%2
		group := "fresh-shallow"
		if i >= 16 {
			ops = 5 + i%3
			group = "fresh-deep"
		}
		shape := randomLogicShape(r, ops)
		if excluded[shape] {
			continue
		}
		excluded[shape] = true
		p := instantiate(shape)
		c, err := ParseNamedCircuit(p, 8)
		if err != nil {
			panic(err)
		}
		for v := 0; v < 256; v++ {
			reg := registerAssignment(8, v)
			y, err := c.Evaluate(reg)
			if err != nil {
				panic(err)
			}
			d.Composition = append(d.Composition, NamedCase{p, RegisterText(reg), y, true, group})
		}
		i++
	}
	return d
}

func TestNamedRNNCompositionProtocol(t *testing.T) {
	d := namedRNNCompositionData()
	seen := map[string]bool{}
	keys := map[string]bool{}
	for _, e := range d.Training[1] {
		seen[namedStructure(e.Program)] = true
		key := e.Program + e.Register
		if keys[key] {
			t.Fatal("duplicate training example")
		}
		keys[key] = true
	}
	for _, e := range d.HeldOut[1] {
		if keys[e.Program+e.Register] {
			t.Fatal("register split leakage")
		}
	}
	prior := namedFinalDatasets()
	for _, e := range prior.Composition {
		seen[namedStructure(e.Program)] = true
	}
	for _, e := range d.Composition {
		if seen[namedStructure(e.Program)] {
			t.Fatal("fresh structural leakage")
		}
	}
	for _, pool := range [][]NamedCase{d.Training[1], d.HeldOut[1], d.Composition} {
		for _, e := range pool {
			reg, _ := ParseRegister(e.Register, 8)
			y, err := namedIndependent(e.Program, reg)
			if err != nil || y != e.Target {
				t.Fatal("bad label", fmt.Sprint(e))
			}
		}
	}
	if len(d.Composition) != 8192 {
		t.Fatal("unexpected confirmation size")
	}
}
