// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// checktools CLI: dsh TypeScript tool parameter lexing, ACP rawInput drift check

// Command checktools compares the dsh tool parameters declared in a DeepSeek
// Harness checkout with the ACP rawInput types returned by [dsh.NewToolInput].
//
//	git clone https://github.com/deepseek-ai/deepseek-harness /tmp/dsh
//	git -C /tmp/dsh checkout <release tag>
//	go run ./providers/dsh/internal/checktools /tmp/dsh
//
// A dsh tool package, named tool-*, declares each tool's arguments as an
// object literal, `parameters: {...}` or a constant of one, next to
// `name: '<tool>'`. The command lexes that literal: each top-level key
// is a member, and a spread contributes the keys of the object literals it
// contains, or of the object a called method returns, such as
// sandbox.schemaFields(). Nested schemas are not compared. It prints each
// difference and the tools genai does not type, and exits 1 on a difference.
package main

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"

	"github.com/maruel/genai/internal/wirecheck"
	"github.com/maruel/genai/providers/dsh"
)

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: checktools <deepseek-harness checkout>")
		os.Exit(2)
	}
	n, err := run(os.Args[1], os.Stdout)
	if err == nil && n != 0 {
		err = fmt.Errorf("%d differences", n)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "checktools:", err)
		os.Exit(1)
	}
}

func run(root string, w io.Writer) (int, error) {
	srcs, err := sources(filepath.Join(root, "packages"))
	if err != nil {
		return 0, err
	}
	tools, err := declarations(srcs)
	if err != nil {
		return 0, err
	}
	n := 0
	var untyped []string
	for _, name := range slices.Sorted(maps.Keys(tools)) {
		in := dsh.NewToolInput(name)
		if in == nil {
			untyped = append(untyped, name)
			continue
		}
		for _, d := range wirecheck.Diff(tools[name], reflect.TypeOf(in)) {
			n++
			if _, err := fmt.Fprintf(w, "%s %T: %s\n", name, in, d); err != nil {
				return n, err
			}
		}
	}
	if _, err := fmt.Fprintf(w, "untyped: %s\n", strings.Join(untyped, ", ")); err != nil {
		return n, err
	}
	return n, nil
}

// sources reads the TypeScript sources of the tool packages under dir, named
// tool-*, skipping tests. Other packages, such as API catalogs, reuse the
// name key.
func sources(dir string) (map[string]string, error) {
	out := map[string]string{}
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error { //nolint:gosec // The user names the checkout to read.
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case "node_modules", "experimental", "test", "tests", "dist":
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.Contains(p, string(filepath.Separator)+"tool-") || !strings.HasSuffix(p, ".ts") || strings.HasSuffix(p, ".test.ts") || strings.HasSuffix(p, ".spec.ts") || strings.HasSuffix(p, ".d.ts") {
			return nil
		}
		b, err := os.ReadFile(p) //nolint:gosec // A source file of the named checkout.
		if err != nil {
			return err
		}
		out[p] = string(b)
		return nil
	})
	return out, err
}

var toolName = regexp.MustCompile(`\bname: '([a-z_]+)',`)

var constName = regexp.MustCompile(`^([A-Za-z_][A-Za-z0-9_]*),`)

// declarations returns the parameters of each tool declared in srcs, merged
// across declarations of the same name.
func declarations(srcs map[string]string) (map[string]wirecheck.Object, error) {
	out := map[string]wirecheck.Object{}
	for _, p := range slices.Sorted(maps.Keys(srcs)) {
		src := srcs[p]
		ms := toolName.FindAllStringSubmatchIndex(src, -1)
		for i, m := range ms {
			end := len(src)
			if i+1 < len(ms) {
				end = ms[i+1][0]
			}
			rel := strings.Index(src[m[1]:end], "parameters: ")
			if rel < 0 || !sameObject(src, m[1], m[1]+rel) {
				continue
			}
			pos := m[1] + rel + len("parameters: ")
			if id := constName.FindStringSubmatch(src[pos:]); id != nil {
				// parameters: NAME refers to a constant of the same file.
				def := regexp.MustCompile(`\bconst ` + id[1] + `\b[^=]*= \{`).FindStringIndex(src)
				if def == nil {
					return nil, fmt.Errorf("%s: %s: constant %s not found", p, src[m[2]:m[3]], id[1])
				}
				pos = def[1] - 1
			}
			if src[pos] != '{' {
				return nil, fmt.Errorf("%s: %s parameters are not an object literal", p, src[m[2]:m[3]])
			}
			obj, err := parseObject(src, pos, srcs)
			if err != nil {
				return nil, fmt.Errorf("%s: %s: %w", p, src[m[2]:m[3]], err)
			}
			name := src[m[2]:m[3]]
			if out[name] == nil {
				out[name] = wirecheck.Object{}
			}
			out[name].Merge(obj)
		}
	}
	return out, nil
}

// sameObject reports whether src[start:end] stays in one object literal: it
// opens or closes no bracket outside strings and comments.
func sameObject(src string, start, end int) bool {
	for i := start; i < end; {
		switch c := src[i]; {
		case strings.IndexByte("{}[]", c) >= 0:
			return false
		case strings.IndexByte("`'\"", c) >= 0 || c == '/' && i+1 < end && (src[i+1] == '/' || src[i+1] == '*'):
			next, err := skip(src, i)
			if err != nil {
				return false
			}
			i = next
		default:
			i++
		}
	}
	return true
}

// parseObject returns the keys of the object literal opening at src[pos].
func parseObject(src string, pos int, srcs map[string]string) (wirecheck.Object, error) {
	end, err := skip(src, pos)
	if err != nil {
		return nil, err
	}
	out := wirecheck.Object{}
	for _, entry := range split(src, pos+1, end-1) {
		e := strings.TrimSpace(src[entry[0]:entry[1]])
		if e == "" {
			continue
		}
		if rest, ok := strings.CutPrefix(e, "..."); ok {
			obj, err := spread(src, entry[0]+strings.Index(src[entry[0]:entry[1]], "...")+3, entry[1], rest, srcs)
			if err != nil {
				return nil, err
			}
			out.Merge(obj)
			continue
		}
		key, _, ok := strings.Cut(e, ":")
		if !ok {
			return nil, fmt.Errorf("unsupported entry %q", firstLine(e))
		}
		out[strings.Trim(strings.TrimSpace(key), `'"`)] = nil
	}
	return out, nil
}

var methodCall = regexp.MustCompile(`\.([A-Za-z]+)\(\)`)

// spread returns the keys a spread expression src[start:end] contributes: the
// keys of each object literal at its top level and of the object literal each
// argumentless method call in it returns.
func spread(src string, start, end int, expr string, srcs map[string]string) (wirecheck.Object, error) {
	out := wirecheck.Object{}
	found := false
	for i := start; i < end; {
		switch src[i] {
		case '{':
			obj, err := parseObject(src, i, srcs)
			if err != nil {
				return nil, err
			}
			out.Merge(obj)
			found = true
			fallthrough
		case '(', '[', '\'', '"', '`':
			next, err := skip(src, i)
			if err != nil {
				return nil, err
			}
			i = next
		default:
			if src[i] == '/' && i+1 < end && (src[i+1] == '/' || src[i+1] == '*') {
				next, err := skip(src, i)
				if err != nil {
					return nil, err
				}
				i = next
				continue
			}
			i++
		}
	}
	for _, m := range methodCall.FindAllStringSubmatch(expr, -1) {
		obj, err := returned(m[1], srcs)
		if err != nil {
			return nil, err
		}
		out.Merge(obj)
		found = true
	}
	if !found {
		return nil, fmt.Errorf("unresolved spread %q", firstLine(expr))
	}
	return out, nil
}

// returned returns the keys of the object literal that method name returns.
func returned(name string, srcs map[string]string) (wirecheck.Object, error) {
	def := regexp.MustCompile(`\n\s*` + name + `\(\)[^{\n]*\{`)
	for _, p := range slices.Sorted(maps.Keys(srcs)) {
		src := srcs[p]
		loc := def.FindStringIndex(src)
		if loc == nil {
			continue
		}
		body := loc[1] - 1
		bodyEnd, err := skip(src, body)
		if err != nil {
			return nil, err
		}
		ret := strings.Index(src[body:bodyEnd], "return {")
		if ret < 0 {
			return nil, fmt.Errorf("%s: %s() returns no object literal", p, name)
		}
		return parseObject(src, body+ret+len("return "), srcs)
	}
	return nil, fmt.Errorf("method %s() not found", name)
}

// split returns the ranges of the comma-separated entries in src[start:end].
func split(src string, start, end int) [][2]int {
	var out [][2]int
	from := start
	for i := start; i < end; {
		switch c := src[i]; {
		case c == ',':
			out = append(out, [2]int{from, i})
			i++
			from = i
		case strings.IndexByte("{([`'\"", c) >= 0 || c == '/' && i+1 < end && (src[i+1] == '/' || src[i+1] == '*'):
			next, err := skip(src, i)
			if err != nil {
				// An unbalanced entry ends the object.
				return append(out, [2]int{from, end})
			}
			i = next
		default:
			i++
		}
	}
	return append(out, [2]int{from, end})
}

// skip returns the index after the bracketed group, string or comment
// starting at src[pos].
func skip(src string, pos int) (int, error) {
	switch c := src[pos]; c {
	case '\'', '"':
		for i := pos + 1; i < len(src); i++ {
			switch src[i] {
			case '\\':
				i++
			case c:
				return i + 1, nil
			}
		}
	case '`':
		for i := pos + 1; i < len(src); i++ {
			switch {
			case src[i] == '\\':
				i++
			case src[i] == '`':
				return i + 1, nil
			case strings.HasPrefix(src[i:], "${"):
				next, err := skip(src, i+1)
				if err != nil {
					return 0, err
				}
				i = next - 1
			}
		}
	case '/':
		if src[pos+1] == '/' {
			if i := strings.IndexByte(src[pos:], '\n'); i >= 0 {
				return pos + i + 1, nil
			}
			return len(src), nil
		}
		if i := strings.Index(src[pos+2:], "*/"); i >= 0 {
			return pos + 2 + i + 2, nil
		}
	case '{', '(', '[':
		closer := map[byte]byte{'{': '}', '(': ')', '[': ']'}[c]
		for i := pos + 1; i < len(src); {
			switch d := src[i]; {
			case d == closer:
				return i + 1, nil
			case strings.IndexByte("{([`'\"", d) >= 0 || d == '/' && i+1 < len(src) && (src[i+1] == '/' || src[i+1] == '*'):
				next, err := skip(src, i)
				if err != nil {
					return 0, err
				}
				i = next
			default:
				i++
			}
		}
	}
	return 0, errors.New("unterminated group at " + firstLine(src[pos:min(pos+40, len(src))]))
}

func firstLine(s string) string {
	s, _, _ = strings.Cut(s, "\n")
	return s
}
