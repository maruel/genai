// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the provider option types.

package genai

import (
	"net/http"
	"testing"
)

type mockModel struct {
	id string
}

func (m mockModel) GetID() string  { return m.id }
func (m mockModel) String() string { return m.id }
func (m mockModel) Context() int64 { return 4096 }

func TestProviderOptionAPIKey(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionAPIKey("sk-key").Validate(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionAPIKey("").Validate(); err == nil || err.Error() != "ProviderOptionAPIKey cannot be empty" {
			t.Fatalf("want %q, got %q", "ProviderOptionAPIKey cannot be empty", err)
		}
	})
}

func TestProviderOptionRemote(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionRemote("http://localhost:8080").Validate(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionRemote("").Validate(); err == nil || err.Error() != "ProviderOptionRemote cannot be empty" {
			t.Fatalf("want %q, got %q", "ProviderOptionRemote cannot be empty", err)
		}
	})
}

func TestProviderOptionModel(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		for _, v := range []ProviderOptionModel{"gpt-4", ModelCheap, ModelGood, ModelSOTA} {
			if err := v.Validate(); err != nil {
				t.Fatalf("%q: %v", v, err)
			}
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionModel("").Validate(); err == nil || err.Error() != "ProviderOptionModel cannot be empty" {
			t.Fatalf("want %q, got %q", "ProviderOptionModel cannot be empty", err)
		}
	})
}

func TestProviderOptionModalities(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		if err := (ProviderOptionModalities{ModalityText}).Validate(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		tests := []struct {
			name   string
			in     ProviderOptionModalities
			errMsg string
		}{
			{
				name:   "empty",
				in:     ProviderOptionModalities{},
				errMsg: "ProviderOptionModalities cannot be empty",
			},
			{
				name:   "invalid modality",
				in:     ProviderOptionModalities{"invalid"},
				errMsg: "invalid Modality: \"invalid\"",
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()

				if err := tt.in.Validate(); err == nil || err.Error() != tt.errMsg {
					t.Fatalf("want %q, got %q", tt.errMsg, err)
				}
			})
		}
	})
}

func TestProviderOptionPreloadedModels(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionPreloadedModels([]Model{mockModel{id: "m1"}}).Validate(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionPreloadedModels(nil).Validate(); err == nil || err.Error() != "ProviderOptionPreloadedModels cannot be empty" {
			t.Fatalf("want %q, got %q", "ProviderOptionPreloadedModels cannot be empty", err)
		}
	})
}

func TestProviderOptionTransportWrapper(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		fn := ProviderOptionTransportWrapper(func(rt http.RoundTripper) http.RoundTripper { return rt })
		if err := fn.Validate(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionTransportWrapper(nil).Validate(); err == nil || err.Error() != "ProviderOptionTransportWrapper cannot be nil" {
			t.Fatalf("want %q, got %q", "ProviderOptionTransportWrapper cannot be nil", err)
		}
	})
}

func TestProviderOptionStarterWrapper(t *testing.T) {
	t.Parallel()

	t.Run("valid", func(t *testing.T) {
		t.Parallel()

		fn := ProviderOptionStarterWrapper(func(s Starter) Starter { return s })
		if err := fn.Validate(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()

		if err := ProviderOptionStarterWrapper(nil).Validate(); err == nil || err.Error() != "ProviderOptionStarterWrapper cannot be nil" {
			t.Fatalf("want %q, got %q", "ProviderOptionStarterWrapper cannot be nil", err)
		}
	})
}
