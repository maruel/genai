// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the DTO and upstream schema comparison.

package wirecheck

import (
	"encoding/json/jsontext"
	"reflect"
	"slices"
	"testing"
)

type inner struct {
	A string `json:"a"`
	B string `json:"b,omitzero"`
}

type base struct {
	Embedded string
}

type dto struct {
	base

	Name   string         `json:"name"`
	Items  []inner        `json:"items,omitzero"`
	Ptr    *inner         `json:"ptr,omitzero"`
	Raw    jsontext.Value `json:"raw,omitzero"`
	Local  string         `json:"local,omitzero"`
	Hidden string         `json:"-"`
}

func TestDiff(t *testing.T) {
	t.Parallel()
	want := Object{"Embedded": nil, "name": nil, "items": Object{"a": nil, "c": nil}, "raw": Object{"x": nil}, "upstream": nil}
	want.Merge(Object{"ptr": Object{"a": nil}, "items": Object{"b": nil}})
	got := Diff(want, reflect.TypeFor[dto](), "local")
	if w := []string{"extra ptr.b", "missing items.c", "missing upstream"}; !slices.Equal(got, w) {
		t.Errorf("Diff = %q, want %q", got, w)
	}
	if got := Diff(Object{"name": nil}, reflect.TypeFor[*dto]()); !slices.Contains(got, "extra local") {
		t.Errorf("Diff = %q, want extra local", got)
	}
}
