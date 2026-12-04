package ds4

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func streamResponsesBody(t *testing.T, lines ...string) error {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, line := range lines {
			fmt.Fprintf(w, "data: %s\n\n", line)
		}
	}))
	defer server.Close()
	target := backend{baseURL: server.URL, apiKey: "k", protocol: ProtocolResponses, path: "/responses"}
	return New("k").Chat().streamResponses(context.Background(), target, &ChatRequest{Model: "m"},
		func(ChatStreamChunk) error { return nil })
}

const (
	truncCreated   = `{"type":"response.created","response":{"id":"r","model":"m"}}`
	truncDelta     = `{"type":"response.output_text.delta","delta":"par"}`
	truncCompleted = `{"type":"response.completed","response":{"status":"completed"}}`
	truncIncomplet = `{"type":"response.incomplete","response":{"status":"incomplete"}}`
)

func TestResponsesStream_TruncationIsAnError(t *testing.T) {
	cases := map[string][]string{
		"empty":      nil,
		"partial":    {truncCreated, truncDelta},
		"done-only":  {truncCreated, truncDelta, "[DONE]"},
		"done-alone": {"[DONE]"},
	}
	for name, lines := range cases {
		t.Run(name, func(t *testing.T) {
			if err := streamResponsesBody(t, lines...); !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Fatalf("err = %v, want unexpected EOF", err)
			}
		})
	}
}

func TestResponsesStream_TerminalEventsSucceed(t *testing.T) {
	for name, terminal := range map[string]string{"completed": truncCompleted, "incomplete": truncIncomplet} {
		t.Run(name, func(t *testing.T) {
			if err := streamResponsesBody(t, truncCreated, truncDelta, terminal); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestResponsesStream_FailureKeepsAPIError(t *testing.T) {
	err := streamResponsesBody(t, truncCreated, `{"type":"response.failed","response":{"error":{"message":"boom","code":"x"}}}`)
	var apiErr *APIError
	if !errors.As(err, &apiErr) || errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("err = %v, want APIError", err)
	}
}
