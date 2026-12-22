// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// DTO schema drift: Go struct JSON members vs upstream object schema diff

// Package wirecheck compares the JSON members of a Go DTO with an upstream
// object schema.
//
// The schema checkers under providers/*/internal/ build an [Object] from an
// upstream source, such as a binary's type descriptors or a TypeScript tool
// declaration, and report each difference with [Diff].
package wirecheck

import (
	"encoding/json/jsontext"
	"maps"
	"reflect"
	"slices"
	"strings"
)

// Object maps an object's member names to their nested object schema. A nil
// value is a member whose value is not an object, or whose members are not
// known.
type Object map[string]Object

// Merge adds o2's members to o, merging nested objects. Upstream variants of
// one payload merge into the union a decoder must accept.
func (o Object) Merge(o2 Object) {
	for k, v := range o2 {
		switch cur, ok := o[k]; {
		case !ok || cur == nil:
			o[k] = v
		case v != nil:
			cur.Merge(v)
		}
	}
}

// Diff returns one line per difference between want and the JSON members of
// t, sorted: "missing <path>" for an upstream member t lacks and "extra
// <path>" for a member of t that upstream lacks. It recurses into members
// that are objects on both sides. Members of t named in allow are never
// extra.
func Diff(want Object, t reflect.Type, allow ...string) []string {
	var out []string
	diff("", want, t, allow, &out)
	slices.Sort(out)
	return out
}

var jsontextValue = reflect.TypeFor[jsontext.Value]()

// Members returns the JSON member names of struct type t, or of the struct
// t points to, and their Go types. Embedded structs without a JSON name are
// inlined, as encoding/json/v2 does.
func Members(t reflect.Type) map[string]reflect.Type {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	out := map[string]reflect.Type{}
	if t.Kind() != reflect.Struct {
		return out
	}
	for f := range t.Fields() {
		tag := f.Tag.Get("json")
		if tag == "-" || (!f.IsExported() && !f.Anonymous) {
			continue
		}
		name, opts, _ := strings.Cut(tag, ",")
		if f.Anonymous && name == "" || strings.Contains(","+opts+",", ",inline,") {
			maps.Copy(out, Members(f.Type))
			continue
		}
		if name == "" {
			name = f.Name
		}
		out[name] = f.Type
	}
	return out
}

func diff(prefix string, want Object, t reflect.Type, allow []string, out *[]string) {
	got := Members(t)
	for _, name := range slices.Sorted(maps.Keys(want)) {
		f, ok := got[name]
		if !ok {
			*out = append(*out, "missing "+prefix+name)
			continue
		}
		if w := want[name]; w != nil {
			if e := structElem(f); e != nil {
				diff(prefix+name+".", w, e, nil, out)
			}
		}
	}
	for _, name := range slices.Sorted(maps.Keys(got)) {
		if _, ok := want[name]; !ok && !slices.Contains(allow, name) {
			*out = append(*out, "extra "+prefix+name)
		}
	}
}

// structElem returns the struct type a member decodes into, through pointers,
// slices, arrays and map values, or nil when it is not a struct.
func structElem(t reflect.Type) reflect.Type {
	for {
		switch t.Kind() {
		case reflect.Pointer, reflect.Slice, reflect.Array, reflect.Map:
			if t == jsontextValue {
				return nil
			}
			t = t.Elem()
		case reflect.Struct:
			return t
		default:
			return nil
		}
	}
}
