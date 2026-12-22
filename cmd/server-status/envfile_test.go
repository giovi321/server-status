package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseEnvFile(t *testing.T) {
	in := strings.Join([]string{
		"# a comment",
		"; another comment",
		"",
		"PLAIN=value",
		"SPACED = padded ",
		`DOUBLE="with spaces # not a comment"`,
		"SINGLE='single $quoted'",
		"EMPTY=",
		"  INDENTED=yes",
		"=novalue",
		"no equals sign",
		"1BAD=x",
		"WITH_EQ=a=b",
		`MIXED="unterminated`,
	}, "\n")
	got := parseEnvFile(strings.NewReader(in))
	want := map[string]string{
		"PLAIN": "value", "SPACED": "padded", "DOUBLE": "with spaces # not a comment",
		"SINGLE": "single $quoted", "EMPTY": "", "INDENTED": "yes", "WITH_EQ": "a=b",
		"MIXED": `"unterminated`,
	}
	if len(got) != len(want) {
		t.Errorf("got %v, want %v", got, want)
	}
	for k, v := range want {
		if g, ok := got[k]; !ok || g != v {
			t.Errorf("%s = %q (present %v), want %q", k, g, ok, v)
		}
	}
}

func TestLoadEnvFileDoesNotOverride(t *testing.T) {
	path := filepath.Join(t.TempDir(), "server-status.env")
	if err := os.WriteFile(path, []byte("SS_TEST_SET=from-file\nSS_TEST_NEW=from-file\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("SS_TEST_SET", "from-env")
	os.Unsetenv("SS_TEST_NEW")
	t.Cleanup(func() { os.Unsetenv("SS_TEST_NEW") })
	loadEnvFile(path)
	if os.Getenv("SS_TEST_SET") != "from-env" {
		t.Errorf("a set variable was overridden: %q", os.Getenv("SS_TEST_SET"))
	}
	if os.Getenv("SS_TEST_NEW") != "from-file" {
		t.Errorf("SS_TEST_NEW = %q", os.Getenv("SS_TEST_NEW"))
	}
}

func TestLoadEnvFileMissingIsSilent(t *testing.T) {
	loadEnvFile(filepath.Join(t.TempDir(), "absent.env")) // must not panic or fail
}

func TestEnvFileSubcommands(t *testing.T) {
	for _, c := range []string{"smart-tests", "maintenance", "storage", "peers"} {
		if !readsEnvFile(c) {
			t.Errorf("%s does not read the env file", c)
		}
	}
	if readsEnvFile("") || readsEnvFile("other") {
		t.Error("env file read for a non-subcommand")
	}
}

func TestParseEnvFileUnescapes(t *testing.T) {
	in := strings.Join([]string{
		`UNQUOTED=pa\ss\\word\$x`,
		`DQ="say \"hi\" \\ \$HOME \n done"`,
		`SQ='raw \n \\ stays'`,
		`DQ2="a\b x\ny \` + "`" + `tick"`,
		`TRAIL=value\`,
	}, "\n")
	got := parseEnvFile(strings.NewReader(in))
	want := map[string]string{
		"UNQUOTED": `pass\word$x`,
		"DQ":       `say "hi" \ $HOME \n done`, // \n stays two characters
		"DQ2":      `a\b x\ny ` + "`" + `tick`,
		"SQ":       `raw \n \\ stays`,
		"TRAIL":    "value",
	}
	for k, v := range want {
		if got[k] != v {
			t.Errorf("%s = %q, want %q", k, got[k], v)
		}
	}
}
