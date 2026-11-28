// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Smoke testing for the scoreboard command.

package main

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"fmt"
	"io"
	"os"

	"github.com/maruel/genai"
	"github.com/maruel/genai/internal"
	"github.com/maruel/genai/providers"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genai/smoke"
)

func smokeModel(ctx context.Context, w io.Writer, provider, model string) error {
	// TODO: We may want to run in strict mode?
	// TODO: We will want to record the HTTP requests, it's wasteful otherwise.
	if _, err := providers.All[provider].Factory(ctx, genai.ProviderOptionModel(model)); err != nil {
		return err
	}
	pf := func(name string) genai.Provider {
		p, _ := providers.All[provider].Factory(ctx, genai.ProviderOptionModel(model))
		return p
	}
	sc, usage, err := smoke.Chat{}.Run(ctx, smoke.Direct(pf), scoreboard.Model{Model: model}, scoreboard.WireHTTP, nil)
	if err != nil {
		return err
	}
	b, err := json.Marshal(sc, internal.JSONMarshalOptions, jsontext.Multiline(true), jsontext.WithIndent("  "), jsontext.EscapeForHTML(true), jsontext.EscapeForJS(true))
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(w, "%s\n", string(b))
	_, _ = fmt.Fprintf(os.Stderr, "Usage: %s\n", usage.String())
	return nil
}
