// Copyright 2025 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for the ghrelease package.

package ghrelease

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"testing"

	"github.com/klauspost/compress/zstd"
)

func TestExtractArchive(t *testing.T) {
	t.Parallel()

	t.Run("TarZst", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		archivePath := filepath.Join(dir, "test.tar.zst")
		createArchive(t, archivePath, map[string]string{
			"subdir/hello.txt": "hello world",
			"subdir/foo.bin":   "foo content",
		})
		dstDir := filepath.Join(dir, "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := ExtractArchive(archivePath, dstDir, []string{"hello.txt", "foo.bin"}, false); err != nil {
			t.Fatal(err)
		}
		assertFileContent(t, filepath.Join(dstDir, "hello.txt"), "hello world")
		assertFileContent(t, filepath.Join(dstDir, "foo.bin"), "foo content")
	})
	t.Run("GlobMatch", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		archivePath := filepath.Join(dir, "test.zip")
		createArchive(t, archivePath, map[string]string{
			"lib/foo.dll": "dll1",
			"lib/bar.dll": "dll2",
			"lib/baz.so":  "so1",
		})
		dstDir := filepath.Join(dir, "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := ExtractArchive(archivePath, dstDir, []string{"*.dll"}, false); err != nil {
			t.Fatal(err)
		}
		assertFileContent(t, filepath.Join(dstDir, "foo.dll"), "dll1")
		assertFileContent(t, filepath.Join(dstDir, "bar.dll"), "dll2")
		if _, err := os.Stat(filepath.Join(dstDir, "baz.so")); err == nil {
			t.Fatal("baz.so should not have been extracted")
		}
	})
	t.Run("SymlinkEscape", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		archivePath := filepath.Join(dir, "test.tar.gz")
		// Symlink with path traversal is silently skipped when flattening.
		createTarGzWithSymlink(t, archivePath, "lib/real.txt", "data", "lib/evil.txt", "../../../etc/passwd")
		dstDir := filepath.Join(dir, "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := ExtractArchive(archivePath, dstDir, []string{"*"}, false); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(filepath.Join(dstDir, "evil.txt")); err == nil {
			t.Fatal("evil.txt should not have been extracted")
		}
	})
	t.Run("UnsupportedFormat", func(t *testing.T) {
		t.Parallel()

		if err := ExtractArchive("file.rar", ".", nil, false); err == nil {
			t.Fatal("expected error for unsupported format")
		}
	})

	// --- preserveDir=true tests ---

	t.Run("PreserveDir_TarGz", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		archivePath := filepath.Join(dir, "test.tar.gz")
		createArchive(t, archivePath, map[string]string{
			"bin/ollama":      "binary",
			"lib/ollama/a.so": "lib-a",
			"lib/ollama/b.so": "lib-b",
			"other/junk.txt":  "junk",
		})
		dstDir := filepath.Join(dir, "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := ExtractArchive(archivePath, dstDir, []string{"bin/ollama", "lib/ollama/..."}, true); err != nil {
			t.Fatal(err)
		}
		assertFileContent(t, filepath.Join(dstDir, "bin", "ollama"), "binary")
		assertFileContent(t, filepath.Join(dstDir, "lib", "ollama", "a.so"), "lib-a")
		assertFileContent(t, filepath.Join(dstDir, "lib", "ollama", "b.so"), "lib-b")
		// junk.txt was not matched by any pattern.
		if _, err := os.Stat(filepath.Join(dstDir, "other", "junk.txt")); err == nil {
			t.Fatal("junk.txt should not have been extracted")
		}
	})

	t.Run("PreserveDir_SymlinkWithin", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		archivePath := filepath.Join(dir, "test.tar.gz")
		createTarGzWithSymlink(t, archivePath, "lib/ollama/real.so", "content", "lib/ollama/link.so", "real.so")
		dstDir := filepath.Join(dir, "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := ExtractArchive(archivePath, dstDir, []string{"lib/ollama/..."}, true); err != nil {
			t.Fatal(err)
		}
		assertFileContent(t, filepath.Join(dstDir, "lib", "ollama", "real.so"), "content")
		target, err := os.Readlink(filepath.Join(dstDir, "lib", "ollama", "link.so"))
		if err != nil {
			t.Fatal(err)
		}
		if filepath.Base(target) != "real.so" || !filepath.IsAbs(target) {
			t.Fatalf("symlink target: got %q, want absolute path ending with real.so", target)
		}
	})

	t.Run("PreserveDir_SymlinkEscape_Errors", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		archivePath := filepath.Join(dir, "test.tar.gz")
		// Symlink escaping dstDir must error in preserve mode (security).
		createTarGzWithSymlink(t, archivePath, "lib/real.txt", "data", "lib/evil.txt", "../../../etc/passwd")
		dstDir := filepath.Join(dir, "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := ExtractArchive(archivePath, dstDir, []string{"lib/..."}, true); err == nil {
			t.Fatal("expected error for symlink escape in preserve mode")
		}
	})

	t.Run("PreserveDir_ExtractAll", func(t *testing.T) {
		t.Parallel()

		dir := t.TempDir()
		archivePath := filepath.Join(dir, "test.tar.gz")
		createArchive(t, archivePath, map[string]string{
			"bin/ollama":     "binary",
			"lib/a.so":       "a",
			"other/junk.txt": "junk",
		})
		dstDir := filepath.Join(dir, "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		// nil wantedFiles means extract everything.
		if err := ExtractArchive(archivePath, dstDir, nil, true); err != nil {
			t.Fatal(err)
		}
		assertFileContent(t, filepath.Join(dstDir, "bin", "ollama"), "binary")
		assertFileContent(t, filepath.Join(dstDir, "lib", "a.so"), "a")
		assertFileContent(t, filepath.Join(dstDir, "other", "junk.txt"), "junk")
	})
}

func TestGetLatestRelease(t *testing.T) {
	t.Parallel()

	t.Run("NotFound", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.NotFound(w, r)
		}))
		t.Cleanup(srv.Close)

		if _, err := GetLatestRelease(t.Context(), apiClient(t, srv), "no", "repo"); err == nil {
			t.Fatal("expected error for 404")
		}
	})
}

func TestGetRelease(t *testing.T) {
	t.Parallel()

	t.Run("Valid", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/repos/owner/repo/releases/tags/v1.0" {
				http.NotFound(w, r)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"tag_name":"v1.0","assets":[{"name":"bin.tar.gz","browser_download_url":"https://example.com/bin.tar.gz"}]}`))
		}))
		t.Cleanup(srv.Close)

		rel, err := GetRelease(t.Context(), apiClient(t, srv), "owner", "repo", "v1.0")
		if err != nil {
			t.Fatal(err)
		}
		if rel.TagName != "v1.0" {
			t.Fatalf("tag: got %q, want %q", rel.TagName, "v1.0")
		}
		if len(rel.Assets) != 1 {
			t.Fatalf("assets: got %d, want 1", len(rel.Assets))
		}
		if rel.Assets[0].Name != "bin.tar.gz" {
			t.Fatalf("asset[0].Name: got %q, want %q", rel.Assets[0].Name, "bin.tar.gz")
		}
	})
}

//nolint:tparallel // t.Setenv in this test forbids t.Parallel at the top level.
func TestDownloadFile(t *testing.T) {
	t.Run("InvalidTokenRetriesUnauthenticated", func(t *testing.T) {
		calls := 0
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls++
			if calls == 1 {
				if got := r.Header.Get("Authorization"); got != "Bearer invalid-token" {
					t.Errorf("Authorization = %q, want invalid token", got)
				}
				http.Error(w, "bad credentials", http.StatusUnauthorized)
				return
			}
			if got := r.Header.Get("Authorization"); got != "" {
				t.Errorf("Authorization = %q, want empty", got)
			}
			_, _ = w.Write([]byte("file content"))
		}))
		t.Cleanup(srv.Close)
		t.Setenv("GITHUB_TOKEN", "invalid-token")

		dst := filepath.Join(t.TempDir(), "downloaded.bin")
		if err := DownloadFile(t.Context(), srv.Client(), srv.URL+"/file.bin", dst); err != nil {
			t.Fatal(err)
		}
		if calls != 2 {
			t.Fatalf("requests = %d, want 2", calls)
		}
		assertFileContent(t, dst, "file content")
	})
	t.Run("HTTPError", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "not found", http.StatusNotFound)
		}))
		t.Cleanup(srv.Close)

		dst := filepath.Join(t.TempDir(), "downloaded.bin")
		if err := DownloadFile(t.Context(), srv.Client(), srv.URL+"/missing", dst); err == nil {
			t.Fatal("expected error for 404 response")
		}
	})
}

func TestDownloadAndExtract(t *testing.T) {
	t.Parallel()

	t.Run("TarZstStream", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTarZst(t, w, map[string]string{"dir/hello.txt": "zst-streamed"})
		}))
		t.Cleanup(srv.Close)

		dstDir := filepath.Join(t.TempDir(), "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := DownloadAndExtract(t.Context(), srv.Client(), srv.URL+"/archive.tar.zst", dstDir, []string{"hello.txt"}, false); err != nil {
			t.Fatal(err)
		}
		assertFileContent(t, filepath.Join(dstDir, "hello.txt"), "zst-streamed")
	})
	t.Run("ZipFallback", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeZip(t, w, map[string]string{"dir/hello.txt": "zip-streamed"})
		}))
		t.Cleanup(srv.Close)

		dstDir := filepath.Join(t.TempDir(), "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := DownloadAndExtract(t.Context(), srv.Client(), srv.URL+"/archive.zip", dstDir, []string{"hello.txt"}, false); err != nil {
			t.Fatal(err)
		}
		assertFileContent(t, filepath.Join(dstDir, "hello.txt"), "zip-streamed")
	})
	t.Run("HTTPError", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "gone", http.StatusGone)
		}))
		t.Cleanup(srv.Close)

		if err := DownloadAndExtract(t.Context(), srv.Client(), srv.URL+"/archive.tar.gz", t.TempDir(), nil, false); err == nil {
			t.Fatal("expected error for non-200 response")
		}
	})

	// --- preserveDir=true tests ---

	t.Run("PreserveDir_TarGz", func(t *testing.T) {
		t.Parallel()

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			writeTarGz(t, w, map[string]string{
				"bin/ollama":      "binary",
				"lib/ollama/a.so": "a",
			})
		}))
		t.Cleanup(srv.Close)

		dstDir := filepath.Join(t.TempDir(), "out")
		if err := os.Mkdir(dstDir, 0o750); err != nil {
			t.Fatal(err)
		}
		if err := DownloadAndExtract(t.Context(), srv.Client(), srv.URL+"/archive.tar.gz", dstDir, []string{"bin/ollama", "lib/ollama/..."}, true); err != nil {
			t.Fatal(err)
		}
		assertFileContent(t, filepath.Join(dstDir, "bin", "ollama"), "binary")
		assertFileContent(t, filepath.Join(dstDir, "lib", "ollama", "a.so"), "a")
	})
}

//

// apiClient returns a client that sends GitHub API requests to srv.
func apiClient(t *testing.T, srv *httptest.Server) *http.Client {
	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	c := srv.Client()
	c.Transport = hostRewrite{host: u.Host, base: c.Transport}
	return c
}

type hostRewrite struct {
	host string
	base http.RoundTripper
}

func (h hostRewrite) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.URL.Scheme = "http"
	r.URL.Host = h.host
	return h.base.RoundTrip(r)
}

// createArchive creates an archive file at path. The format is determined by
// the file extension (.zip, .tar.gz, .tgz, .tar.zst).
func createArchive(t *testing.T, path string, files map[string]string) {
	f, err := os.Create(path) //nolint:gosec // Test-owned path.
	if err != nil {
		t.Fatal(err)
	}
	switch {
	case hasSuffix(path, ".zip"):
		writeZip(t, f, files)
	case hasSuffix(path, ".tar.gz", ".tgz"):
		writeTarGz(t, f, files)
	case hasSuffix(path, ".tar.zst"):
		writeTarZst(t, f, files)
	default:
		t.Fatalf("unsupported test archive format: %s", path)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func hasSuffix(s string, suffixes ...string) bool {
	for _, sfx := range suffixes {
		if filepath.Ext(s) == sfx || len(s) > len(sfx) && s[len(s)-len(sfx):] == sfx {
			return true
		}
	}
	return false
}

func writeZip(t *testing.T, w io.Writer, files map[string]string) {
	zw := zip.NewWriter(w)
	for name, content := range files {
		fw, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := fw.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
}

func writeTarGz(t *testing.T, w io.Writer, files map[string]string) {
	gw := gzip.NewWriter(w)
	writeTar(t, gw, files)
	if err := gw.Close(); err != nil {
		t.Fatal(err)
	}
}

func writeTarZst(t *testing.T, w io.Writer, files map[string]string) {
	zw, err := zstd.NewWriter(w)
	if err != nil {
		t.Fatal(err)
	}
	writeTar(t, zw, files)
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
}

func writeTar(t *testing.T, w io.Writer, files map[string]string) {
	tw := tar.NewWriter(w)
	for name, content := range files {
		hdr := &tar.Header{
			Name: name,
			Mode: 0o644,
			Size: int64(len(content)),
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
}

func createTarGzWithSymlink(t *testing.T, path, fileName, fileContent, symlinkName, symlinkTarget string) {
	f, err := os.Create(path) //nolint:gosec // Test-owned path.
	if err != nil {
		t.Fatal(err)
	}
	gw := gzip.NewWriter(f)
	tw := tar.NewWriter(gw)
	// Write regular file.
	if err := tw.WriteHeader(&tar.Header{Name: fileName, Mode: 0o644, Size: int64(len(fileContent))}); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write([]byte(fileContent)); err != nil {
		t.Fatal(err)
	}
	// Write symlink.
	if err := tw.WriteHeader(&tar.Header{Name: symlinkName, Typeflag: tar.TypeSymlink, Linkname: symlinkTarget}); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func assertFileContent(t *testing.T, path, want string) {
	got, err := os.ReadFile(path) //nolint:gosec // Test-owned path.
	if err != nil {
		t.Fatalf("reading %s: %v", path, err)
	}
	if string(got) != want {
		t.Fatalf("content mismatch for %s: got %q, want %q", path, got, want)
	}
}
