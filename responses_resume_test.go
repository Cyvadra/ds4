package ds4

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

// resumeTestClient routes model "m" to a Responses endpoint pinned at the
// test server, without model discovery.
func resumeTestClient(serverURL string) *Client {
	client := New("k").WithBaseURL(serverURL).WithOfficialProtocol(ProtocolResponses)
	client.modelsLoaded = true
	client.officialModels = map[string]struct{}{"m": {}}
	return client
}

// writeSSE writes complete events and flushes them before the handler aborts.
func writeSSE(w http.ResponseWriter, events ...string) {
	for _, event := range events {
		fmt.Fprintf(w, "data: %s\n\n", event)
	}
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
}

// handleCancel answers the best-effort cancel request sent for an abandoned
// background response, counting it separately from stream requests.
func handleCancel(w http.ResponseWriter, r *http.Request, cancels *int32) bool {
	if r.Method != http.MethodPost || !strings.HasSuffix(r.URL.Path, "/cancel") {
		return false
	}
	if r.URL.Path != "/responses/resp_1/cancel" {
		panic("unexpected cancel path " + r.URL.Path)
	}
	atomic.AddInt32(cancels, 1)
	w.Header().Set("Content-Type", "application/json")
	fmt.Fprint(w, `{"id":"resp_1","status":"cancelled"}`)
	return true
}

// abortStream simulates a transport failure after some events were delivered.
func abortStream(w http.ResponseWriter, events ...string) {
	writeSSE(w, events...)
	panic(http.ErrAbortHandler)
}

func TestResponsesResumeReconnectsFromCursor(t *testing.T) {
	var (
		mu       sync.Mutex
		requests []string
		bodies   []map[string]any
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		requests = append(requests, r.Method+" "+r.URL.RequestURI())
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if r.Method == http.MethodPost {
			var body map[string]any
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("decode request: %v", err)
				return
			}
			mu.Lock()
			bodies = append(bodies, body)
			mu.Unlock()
			abortStream(w,
				`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m","background":true}}`,
				`{"type":"response.output_text.delta","sequence_number":2,"delta":"hel"}`)
		}
		if got := r.URL.RawQuery; got != "stream=true&starting_after=2" {
			t.Errorf("resume query = %q", got)
		}
		writeSSE(w,
			`{"type":"response.output_text.delta","sequence_number":3,"delta":"lo"}`,
			`{"type":"response.completed","sequence_number":4,"response":{"status":"completed","usage":{"input_tokens":1,"output_tokens":2}}}`)
	}))
	defer server.Close()

	var acc ChatStreamAccumulator
	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(2).Stream(func(chunk ChatStreamChunk) error {
		acc.Add(chunk)
		return nil
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if got := acc.Message().Content; got != "hello" {
		t.Fatalf("content = %q", got)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(requests) != 2 || requests[0] != "POST /responses" || requests[1] != "GET /responses/resp_1?stream=true&starting_after=2" {
		t.Fatalf("requests = %v", requests)
	}
	if len(bodies) != 1 || bodies[0]["background"] != true || bodies[0]["store"] != true || bodies[0]["stream"] != true {
		t.Fatalf("create body = %v", bodies)
	}
}

// A provider that ignores starting_after replays events; the cursor must keep
// their effects from being applied twice.
func TestResponsesResumeSkipsReplayedEvents(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		if r.Method == http.MethodPost {
			abortStream(w,
				`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m","background":true}}`,
				`{"type":"response.output_text.delta","sequence_number":2,"delta":"he"}`)
		}
		writeSSE(w,
			`{"type":"response.output_text.delta","sequence_number":2,"delta":"he"}`,
			`{"type":"response.output_text.delta","sequence_number":3,"delta":"llo"}`,
			`{"type":"response.completed","sequence_number":4,"response":{"status":"completed"}}`)
	}))
	defer server.Close()

	var acc ChatStreamAccumulator
	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(1).Stream(func(chunk ChatStreamChunk) error {
		acc.Add(chunk)
		return nil
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if got := acc.Message().Content; got != "hello" {
		t.Fatalf("content = %q", got)
	}
}

func TestResponsesResumeStopsAtAttemptLimit(t *testing.T) {
	var calls, cancels int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if handleCancel(w, r, &cancels) {
			return
		}
		atomic.AddInt32(&calls, 1)
		w.Header().Set("Content-Type", "text/event-stream")
		if r.Method == http.MethodPost {
			abortStream(w,
				`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m","background":true}}`,
				`{"type":"response.output_text.delta","sequence_number":2,"delta":"a"}`)
		}
		abortStream(w, `{"type":"response.output_text.delta","sequence_number":3,"delta":"b"}`)
	}))
	defer server.Close()

	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(1).Stream(func(ChatStreamChunk) error { return nil })
	var interrupted *StreamInterruptedError
	if !errors.As(err, &interrupted) {
		t.Fatalf("err = %v", err)
	}
	if interrupted.ResumeAttempts != 1 {
		t.Fatalf("ResumeAttempts = %d", interrupted.ResumeAttempts)
	}
	if got := atomic.LoadInt32(&calls); got != 2 {
		t.Fatalf("requests = %d, want 2", got)
	}
	if !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("cause = %v", err)
	}
	if got := atomic.LoadInt32(&cancels); got != 1 {
		t.Fatalf("cancel requests = %d, want 1", got)
	}
}

// A provider that reports the response as non-background has nothing to
// reconnect to, so the interruption is returned without a resume request.
func TestResponsesResumeUnsupportedProvider(t *testing.T) {
	var calls, cancels int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if handleCancel(w, r, &cancels) {
			return
		}
		atomic.AddInt32(&calls, 1)
		w.Header().Set("Content-Type", "text/event-stream")
		abortStream(w,
			`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m","background":false}}`,
			`{"type":"response.output_text.delta","sequence_number":2,"delta":"par"}`)
	}))
	defer server.Close()

	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(3).Stream(func(ChatStreamChunk) error { return nil })
	var interrupted *StreamInterruptedError
	if !errors.As(err, &interrupted) || interrupted.ResumeAttempts != 0 {
		t.Fatalf("err = %v", err)
	}
	if got := atomic.LoadInt32(&calls); got != 1 {
		t.Fatalf("requests = %d, want 1", got)
	}
	if got := atomic.LoadInt32(&cancels); got != 0 {
		t.Fatalf("cancel requests = %d, want 0", got)
	}
}

// Without sequence numbers there is no safe cursor, so a reconnect would
// risk replaying output.
func TestResponsesResumeNeedsSequenceNumbers(t *testing.T) {
	var calls, cancels int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if handleCancel(w, r, &cancels) {
			return
		}
		atomic.AddInt32(&calls, 1)
		w.Header().Set("Content-Type", "text/event-stream")
		abortStream(w,
			`{"type":"response.created","response":{"id":"resp_1","model":"m","background":true}}`,
			`{"type":"response.output_text.delta","delta":"par"}`)
	}))
	defer server.Close()

	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(3).Stream(func(ChatStreamChunk) error { return nil })
	var interrupted *StreamInterruptedError
	if !errors.As(err, &interrupted) || interrupted.ResumeAttempts != 0 {
		t.Fatalf("err = %v", err)
	}
	if got := atomic.LoadInt32(&calls); got != 1 {
		t.Fatalf("requests = %d, want 1", got)
	}
	if got := atomic.LoadInt32(&cancels); got != 1 {
		t.Fatalf("cancel requests = %d, want 1", got)
	}
}

func TestResponsesResumeCallbackErrorStops(t *testing.T) {
	var calls, cancels int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if handleCancel(w, r, &cancels) {
			return
		}
		atomic.AddInt32(&calls, 1)
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w,
			`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m","background":true}}`,
			`{"type":"response.output_text.delta","sequence_number":2,"delta":"x"}`)
	}))
	defer server.Close()

	sentinel := errors.New("stop")
	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(3).Stream(func(chunk ChatStreamChunk) error {
		if chunk.Choices[0].Delta.Content != "" {
			return sentinel
		}
		return nil
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("err = %v", err)
	}
	if got := atomic.LoadInt32(&calls); got != 1 {
		t.Fatalf("requests = %d, want 1", got)
	}
	if got := atomic.LoadInt32(&cancels); got != 1 {
		t.Fatalf("cancel requests = %d, want 1", got)
	}
}

// A reconnect that cannot be opened keeps the interruption contract and
// records the failure for diagnosis.
func TestResponsesResumeFailureKeepsInterruption(t *testing.T) {
	var cancels int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if handleCancel(w, r, &cancels) {
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if r.Method == http.MethodPost {
			abortStream(w,
				`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m","background":true}}`,
				`{"type":"response.output_text.delta","sequence_number":2,"delta":"par"}`)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusNotFound)
		fmt.Fprint(w, `{"error":{"message":"response not found","type":"invalid_request_error"}}`)
	}))
	defer server.Close()

	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(2).Stream(func(ChatStreamChunk) error { return nil })
	var interrupted *StreamInterruptedError
	if !errors.As(err, &interrupted) {
		t.Fatalf("err = %v", err)
	}
	if interrupted.ResumeAttempts != 1 || interrupted.ResponseID != "resp_1" {
		t.Fatalf("interruption = %+v", interrupted)
	}
	var apiErr *APIError
	if !errors.As(interrupted.ResumeError, &apiErr) || apiErr.StatusCode != http.StatusNotFound {
		t.Fatalf("ResumeError = %v", interrupted.ResumeError)
	}
	if got := atomic.LoadInt32(&cancels); got != 1 {
		t.Fatalf("cancel requests = %d, want 1", got)
	}
}

func TestResumeStreamRequiresResponsesStreaming(t *testing.T) {
	if _, err := New("k").Chat().User("q").ResumeStream(1).Build(); err != nil {
		t.Fatalf("build: %v", err)
	}
	if _, err := New("k").Chat().User("q").ResumeStream(-1).Build(); err == nil || !strings.Contains(err.Error(), "at least one attempt") {
		t.Fatalf("negative attempts: %v", err)
	}
	if _, err := New("k").Chat().User("q").ResumeStream(1).Do(); err == nil || !strings.Contains(err.Error(), "Stream") {
		t.Fatalf("non-stream: %v", err)
	}

	client := New("k").WithBaseURL("http://127.0.0.1:0").WithOfficialProtocol(ProtocolChat)
	client.modelsLoaded = true
	client.officialModels = map[string]struct{}{"m": {}}
	err := client.Chat().Model("m").User("q").ResumeStream(1).Stream(func(ChatStreamChunk) error { return nil })
	if err == nil || !strings.Contains(err.Error(), "responses protocol") {
		t.Fatalf("chat protocol: %v", err)
	}
}

func TestResponsesResumeCancelledDuringReconnect(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var cancels int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if handleCancel(w, r, &cancels) {
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if r.Method == http.MethodPost {
			abortStream(w,
				`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m","background":true}}`,
				`{"type":"response.output_text.delta","sequence_number":2,"delta":"par"}`)
		}
		cancel()
		<-r.Context().Done()
	}))
	defer server.Close()

	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(2).
		StreamWithContext(ctx, func(ChatStreamChunk) error { return nil })
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	var interrupted *StreamInterruptedError
	if errors.As(err, &interrupted) {
		t.Fatalf("cancellation reported as interruption: %+v", interrupted)
	}
	// The caller's cancellation must not stop the cleanup request.
	if got := atomic.LoadInt32(&cancels); got != 1 {
		t.Fatalf("cancel requests = %d, want 1", got)
	}
}

// A response that reached a terminal event needs no cancel request.
func TestResponsesResumeCompletedSendsNoCancel(t *testing.T) {
	var cancels int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if handleCancel(w, r, &cancels) {
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w,
			`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m","background":true}}`,
			`{"type":"response.output_text.delta","sequence_number":2,"delta":"ok"}`,
			`{"type":"response.completed","sequence_number":3,"response":{"id":"resp_1","model":"m","status":"completed","output":[]}}`)
	}))
	defer server.Close()

	sentinel := errors.New("stop")
	err := resumeTestClient(server.URL).Chat().Model("m").User("q").ResumeStream(1).Stream(func(chunk ChatStreamChunk) error {
		// Failing on the final chunk still leaves a completed response.
		if chunk.Choices[0].FinishReason != nil {
			return sentinel
		}
		return nil
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("err = %v", err)
	}
	if got := atomic.LoadInt32(&cancels); got != 0 {
		t.Fatalf("cancel requests = %d, want 0", got)
	}
}

// Without ResumeStream the request is not a background response, so nothing
// is cancelled when the caller abandons it.
func TestResponsesNoResumeSendsNoCancel(t *testing.T) {
	var cancels int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if handleCancel(w, r, &cancels) {
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		writeSSE(w,
			`{"type":"response.created","sequence_number":1,"response":{"id":"resp_1","model":"m"}}`,
			`{"type":"response.output_text.delta","sequence_number":2,"delta":"x"}`)
	}))
	defer server.Close()

	sentinel := errors.New("stop")
	err := resumeTestClient(server.URL).Chat().Model("m").User("q").Stream(func(chunk ChatStreamChunk) error {
		if chunk.Choices[0].Delta.Content != "" {
			return sentinel
		}
		return nil
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("err = %v", err)
	}
	if got := atomic.LoadInt32(&cancels); got != 0 {
		t.Fatalf("cancel requests = %d, want 0", got)
	}
}
