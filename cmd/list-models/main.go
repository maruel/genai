// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// list-models CLI: provider model listing, strict mode

// Command list-models fetches and prints out the list of models from the selected providers.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"maps"
	"os"
	"os/signal"
	"reflect"
	"slices"
	"sort"
	"strings"
	"syscall"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/providers"
	"github.com/maruel/genai/providers/huggingface"
)

func printStructDense(v any, indent string) string {
	val := reflect.ValueOf(v)
	if val.Kind() == reflect.Pointer {
		if val.IsNil() {
			return indent + "nil"
		}
		val = val.Elem()
	}
	if val.Kind() != reflect.Struct {
		return indent + fmt.Sprintf("%v", v)
	}
	t := val.Type()
	var fields []string
	// Iterate through struct fields
	for i := range val.NumField() {
		f := val.Field(i)
		fn := t.Field(i).Name
		switch f.Kind() {
		case reflect.Struct:
			// Recursively print nested structs
			v := printStructDense(f.Interface(), indent+"  ")
			fields = append(fields, fmt.Sprintf("%s%s: {\n%s\n}", indent, fn, v))
		case reflect.Pointer:
			if f.IsNil() {
				fields = append(fields, fmt.Sprintf("%s%s: nil", indent, fn))
			} else {
				// Recursively handle pointers
				v := printStructDense(f.Interface(), indent+"  ")
				fields = append(fields, fmt.Sprintf("%s%s: &{\n%s\n}", indent, fn, v))
			}
		case reflect.Slice, reflect.Array:
			if f.Len() == 0 {
				fields = append(fields, fmt.Sprintf("%s%s: []", indent, fn))
			} else {
				var elements []string
				for j := range f.Len() {
					elem := f.Index(j)
					if elem.Kind() == reflect.Struct || elem.Kind() == reflect.Pointer {
						elements = append(elements, printStructDense(elem.Interface(), indent+"  "))
					} else {
						elements = append(elements, fmt.Sprintf("%v", elem.Interface()))
					}
				}
				fields = append(fields, fmt.Sprintf("%s%s: [%s]", indent, fn, strings.Join(elements, ",")))
			}
		default:
			fields = append(fields, fmt.Sprintf("%s%s: %v", indent, fn, f.Interface()))
		}
	}
	return strings.Join(fields, "\n")
}

func getModels(ctx context.Context, provider string) (names []string, byName map[string]genai.Model, err error) {
	cfg := providers.All[provider]
	c, err := cfg.Factory(ctx)
	if err != nil {
		return nil, nil, err
	}
	models, err := c.ListModels(ctx)
	if err != nil {
		return nil, nil, err
	}

	var cheap, good, sota string
	if c2, err2 := cfg.Factory(ctx, genai.ModelCheap); err2 == nil {
		cheap = c2.ModelID()
	}
	if c2, err2 := cfg.Factory(ctx, genai.ModelGood); err2 == nil {
		good = c2.ModelID()
	}
	if c2, err2 := cfg.Factory(ctx, genai.ModelSOTA); err2 == nil {
		sota = c2.ModelID()
	}

	byName = make(map[string]genai.Model, len(models))
	names = make([]string, 0, len(models))
	for _, model := range models {
		if t, ok := model.(*huggingface.Model); ok && t.TrendingScore < 1 {
			continue
		}
		// Print one line per model even when the provider returns a multiline description.
		name := strings.Join(strings.Fields(model.String()), " ")
		id := model.GetID()
		// The same model can be in multiple categories.
		if id == sota {
			name += " 🥇"
		}
		if id == good {
			name += " 🥈"
		}
		if id == cheap {
			name += " 🥉"
		}
		names = append(names, name)
		byName[name] = model
	}
	sort.Slice(names, func(i, j int) bool {
		return strings.ToLower(names[i]) < strings.ToLower(names[j])
	})
	return names, byName, nil
}

func mainImpl() error {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM, os.Interrupt)
	defer stop()

	names := slices.Sorted(maps.Keys(providers.All))
	provider := flag.String("provider", "", "backend to use: "+strings.Join(names, ", "))
	flag.StringVar(provider, "p", "", "alias for -provider")
	all := flag.Bool("all", false, "include all details")
	strict := flag.Bool("strict", false, "assert no unknown fields in the APIs are found")
	flag.Parse()
	if flag.NArg() != 0 {
		return errors.New("unexpected arguments")
	}
	if *strict {
		internal.BeLenient = false
	}
	if *provider == "" {
		return errors.New("-provider is required")
	}
	if !slices.Contains(names, *provider) {
		return fmt.Errorf("unknown backend %q", *provider)
	}
	names, models, err := getModels(ctx, *provider)
	if err != nil {
		return err
	}
	for _, name := range names {
		fmt.Printf("%s\n", name)
		if *all {
			_, _ = os.Stdout.WriteString(printStructDense(models[name], "  ") + "\n")
		}
	}
	return nil
}

func main() {
	if err := mainImpl(); err != nil {
		if !errors.Is(err, context.Canceled) {
			fmt.Fprintf(os.Stderr, "list-models: %s\n", err)
		}
		os.Exit(1)
	}
}
