package ds4

import (
	"errors"
	"io"
	"reflect"
	"strings"
	"testing"
)

func collectSSE(t *testing.T, input string) ([]string, bool, error) {
	t.Helper()
	var got []string
	done, err := parseSSE(strings.NewReader(input), func(data []byte) error {
		got = append(got, string(data))
		return nil
	})
	return got, done, err
}

func TestSSEFramingFields(t *testing.T) {
	cases := map[string]struct {
		in   string
		want []string
		done bool
	}{
		"no space":          {"data:{\"a\":1}\n\ndata:[DONE]\n\n", []string{`{"a":1}`}, true},
		"one space":         {"data: x\n\n", []string{"x"}, false},
		"only one space":    {"data:  x\n\n", []string{" x"}, false},
		"multiline":         {"data: {\"a\":\ndata: 1}\n\n", []string{"{\"a\":\n1}"}, false},
		"crlf":              {"data: a\r\n\r\ndata: b\r\n\r\n", []string{"a", "b"}, false},
		"cr":                {"data: a\r\rdata: b\r\r", []string{"a", "b"}, false},
		"comments, fields":  {": ping\nevent: x\nid: 1\nretry: 5\ndata: a\n\n", []string{"a"}, false},
		"field no colon":    {"data\n\n", []string{""}, false},
		"blank lines":       {"\n\n\ndata: a\n\n\n\n", []string{"a"}, false},
		"bom":               {"\uFEFFdata: a\n\n", []string{"a"}, false},
		"unterminated":      {"data: a\n\ndata: b\n", []string{"a"}, false},
		"unterminated eof":  {"data: a\n\ndata: b", []string{"a"}, false},
		"done unterminated": {"data: [DONE]", nil, false},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			got, done, err := collectSSE(t, tc.in)
			if err != nil || done != tc.done || !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("got %q done=%v err=%v; want %q done=%v", got, done, err, tc.want, tc.done)
			}
		})
	}
}

func TestSSEFramingErrors(t *testing.T) {
	// Pending data is not dispatched when the reader fails mid-event.
	cause := errors.New("reset")
	body := &reliabilityBody{parts: []string{"data: a\n\ndata: b\n"}, cause: cause}
	var got []string
	_, err := parseSSE(body, func(d []byte) error { got = append(got, string(d)); return nil })
	if !errors.Is(err, cause) || !reflect.DeepEqual(got, []string{"a"}) {
		t.Fatalf("got %q err=%v", got, err)
	}

	sentinel := errors.New("callback")
	if _, err := parseSSE(strings.NewReader("data: a\n\n"), func([]byte) error { return sentinel }); err != sentinel {
		t.Fatalf("callback identity lost: %v", err)
	}
	done, err := parseSSE(strings.NewReader("data: a\n\ndata: b\n\n"), func([]byte) error { return errSSETerminal })
	if done || err != nil {
		t.Fatalf("terminal sentinel: done=%v err=%v", done, err)
	}

	big := strings.Repeat("x", maxSSEEventSize/2+1)
	_, err = parseSSE(strings.NewReader("data: "+big+"\ndata: "+big+"\n\n"), func([]byte) error { return nil })
	if err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("aggregate size not bounded: %v", err)
	}
	if _, err := parseSSE(io.LimitReader(strings.NewReader(""), 0), func([]byte) error { return nil }); err != nil {
		t.Fatal(err)
	}
}
