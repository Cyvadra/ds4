package ds4

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
)

// reliabilityBody separates event reads so a terminal event cannot hide an
// accidental subsequent read in bufio.Scanner's read-ahead buffer.
type reliabilityBody struct {
	parts         []string
	cause         error
	reads, closes int
}

func (b *reliabilityBody) Read(p []byte) (int, error) {
	b.reads++
	if len(b.parts) == 0 {
		if b.cause != nil {
			return 0, b.cause
		}
		return 0, io.EOF
	}
	n := copy(p, b.parts[0])
	b.parts[0] = b.parts[0][n:]
	if b.parts[0] == "" {
		b.parts = b.parts[1:]
	}
	return n, nil
}
func (b *reliabilityBody) Close() error { b.closes++; return nil }

type reliabilityTransport struct {
	body  *reliabilityBody
	calls int
}

func (r *reliabilityTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	r.calls++
	return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: r.body, Request: req}, nil
}
func reliabilitySSE(events ...string) []string {
	var out []string
	for _, e := range events {
		out = append(out, "data: "+e+"\n\n")
	}
	return out
}

const reliabilityChatPartial = `{"id":"r","choices":[{"index":0,"delta":{"content":"par"}}]}`
const reliabilityChatFinish = `{"id":"r","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`
const reliabilityFIMPartial = `{"id":"r","choices":[{"index":0,"text":"par"}]}`
const reliabilityFIMFinish = `{"id":"r","choices":[{"index":0,"text":"","finish_reason":"stop"}]}`
const reliabilityAnthStart = `{"type":"message_start","message":{"id":"r","model":"m","usage":{"input_tokens":2}}}`
const reliabilityAnthText = `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"par"}}`
const reliabilityAnthDelta = `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`
const reliabilityAnthStop = `{"type":"message_stop"}`
const reliabilityRespStart = `{"type":"response.created","response":{"id":"r","model":"m"}}`
const reliabilityRespText = `{"type":"response.output_text.delta","delta":"par"}`
const reliabilityRespStop = `{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":2,"output_tokens":3}}}`

type reliabilityAdapter struct {
	name     string
	protocol Protocol
	prefix   []string
	terminal string
}

func reliabilityAdapters() []reliabilityAdapter {
	return []reliabilityAdapter{
		{"chat", ProtocolChat, []string{reliabilityChatPartial}, "[DONE]"},
		{"fim", ProtocolChat, []string{reliabilityFIMPartial}, "[DONE]"},
		{"anthropic", ProtocolAnthropic, []string{reliabilityAnthStart, reliabilityAnthText, reliabilityAnthDelta}, reliabilityAnthStop},
		{"responses", ProtocolResponses, []string{reliabilityRespStart, reliabilityRespText}, reliabilityRespStop},
	}
}
func reliabilityRun(a reliabilityAdapter, body *reliabilityBody, callback func(ChatStreamChunk) error) (error, int) {
	tr := &reliabilityTransport{body: body}
	c := New("k").WithBaseURL("http://stream.invalid").WithOfficialProtocol(ProtocolChat).WithHTTPClient(&http.Client{Transport: tr}).WithRetry(3)
	c.modelsLoaded = true
	c.officialModels = map[string]struct{}{"deepseek-flash": {}}
	b := c.Chat().User("q").IncludeStreamUsage()
	target := backend{baseURL: "http://stream.invalid", apiKey: "k", protocol: a.protocol, path: "/stream"}
	switch a.name {
	case "anthropic":
		return b.streamAnthropic(context.Background(), target, &ChatRequest{Model: "m"}, callback), tr.calls
	case "responses":
		return b.streamResponses(context.Background(), target, &ChatRequest{Model: "m"}, callback), tr.calls
	case "fim":
		err := c.FIM().Prompt("q").Stream(func(f FIMStreamChunk) error {
			ch := ChatStreamChunk{ID: f.ID}
			for _, v := range f.Choices {
				ch.Choices = append(ch.Choices, StreamChoice{Index: v.Index, Delta: Delta{Content: v.Text}, FinishReason: v.FinishReason})
			}
			return callback(ch)
		})
		return err, tr.calls
	default:
		return b.Stream(callback), tr.calls
	}
}

func TestStreamReliabilityLifecycle(t *testing.T) {
	cause := errors.New("read failed")
	for _, a := range reliabilityAdapters() {
		t.Run(a.name, func(t *testing.T) {
			cases := []struct {
				name      string
				events    []string
				cause     error
				complete  bool
				delivered bool
				id        string
			}{
				{name: "empty"},
				{name: "empty read failure", cause: cause},
				{name: "partial", events: a.prefix, delivered: true, id: "r"},
				{name: "partial read failure", events: a.prefix, cause: cause, delivered: true, id: "r"},
				{name: "complete", events: append(append([]string{}, a.prefix...), a.terminal), complete: true, delivered: true, id: "r"},
			}
			if a.protocol != ProtocolChat {
				cases = append(cases, struct {
					name      string
					events    []string
					cause     error
					complete  bool
					delivered bool
					id        string
				}{name: "done is not native terminal", events: append(append([]string{}, a.prefix...), "[DONE]"), delivered: true, id: "r"})
			}
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					body := &reliabilityBody{parts: reliabilitySSE(tc.events...), cause: tc.cause}
					var acc ChatStreamAccumulator
					err, calls := reliabilityRun(a, body, func(ch ChatStreamChunk) error { acc.Add(ch); return nil })
					if calls != 1 || body.closes != 1 {
						t.Fatalf("requests=%d closes=%d", calls, body.closes)
					}
					if tc.complete {
						if err != nil {
							t.Fatal(err)
						}
						if body.reads != len(tc.events) {
							t.Fatalf("read past terminal: reads=%d events=%d", body.reads, len(tc.events))
						}
					} else {
						var interrupted *StreamInterruptedError
						if !errors.As(err, &interrupted) {
							t.Fatalf("want interruption, got %T: %v", err, err)
						}
						want := tc.cause
						if want == nil {
							want = io.ErrUnexpectedEOF
						}
						if !errors.Is(err, want) {
							t.Fatalf("lost cause: %v", err)
						}
						if interrupted.Protocol != a.protocol || interrupted.ResponseID != tc.id || interrupted.ChunksDelivered != tc.delivered {
							t.Fatalf("metadata: %+v", interrupted)
						}
					}
					if tc.delivered && acc.Message().Content != "par" {
						t.Fatalf("partial content lost: %+v", acc.Message())
					}
					if !tc.complete && acc.FinishReason() != "" {
						t.Fatalf("premature finish %q", acc.FinishReason())
					}
					if a.name == "anthropic" {
						if tc.complete && len(acc.Message().anthropicContent) == 0 {
							t.Fatal("missing native final content")
						}
						if !tc.complete && len(acc.Message().anthropicContent) != 0 {
							t.Fatal("premature native final content")
						}
					}
				})
			}
		})
	}
}

func TestStreamReliabilityCallbackIdentity(t *testing.T) {
	for _, a := range reliabilityAdapters() {
		for _, sentinel := range []error{errors.New("callback"), io.EOF, context.Canceled, errSSETerminal, &StreamInterruptedError{Err: io.ErrClosedPipe}} {
			for _, final := range []bool{false, true} {
				t.Run(a.name+"/"+sentinel.Error()+map[bool]string{true: "/final", false: "/first"}[final], func(t *testing.T) {
					events := append(append([]string{}, a.prefix...), a.terminal)
					// Chat/FIM terminal markers have no callback; use finish chunks instead.
					if final && a.name == "chat" {
						events[len(events)-1] = reliabilityChatFinish
					}
					if final && a.name == "fim" {
						events[len(events)-1] = reliabilityFIMFinish
					}
					body := &reliabilityBody{parts: reliabilitySSE(events...)}
					err, calls := reliabilityRun(a, body, func(ch ChatStreamChunk) error {
						if !final || (len(ch.Choices) > 0 && ch.Choices[0].FinishReason != nil) {
							return sentinel
						}
						return nil
					})
					if err != sentinel {
						t.Fatalf("got %T %v, want exact callback %T %v", err, err, sentinel, sentinel)
					}
					if calls != 1 || body.closes != 1 {
						t.Fatalf("requests=%d closes=%d", calls, body.closes)
					}
				})
			}
		}
	}
}

func TestStreamReliabilityMalformedAndProviderErrors(t *testing.T) {
	for _, a := range reliabilityAdapters() {
		t.Run(a.name, func(t *testing.T) {
			body := &reliabilityBody{parts: reliabilitySSE(append(append([]string{}, a.prefix...), "{")...)}
			err, _ := reliabilityRun(a, body, func(ChatStreamChunk) error { return nil })
			var syntax *json.SyntaxError
			var interrupted *StreamInterruptedError
			if !errors.As(err, &syntax) || errors.As(err, &interrupted) {
				t.Fatalf("malformed JSON reclassified: %T %v", err, err)
			}
			var events []string
			if a.name == "anthropic" {
				events = []string{`{"type":"error","error":{"type":"overloaded_error","message":"boom"}}`}
			}
			if a.name == "responses" {
				events = []string{`{"type":"error","code":"overloaded","message":"boom"}`, `{"type":"response.failed","response":{"error":{"code":"failed","message":"boom"}}}`}
			}
			for _, event := range events {
				err, _ := reliabilityRun(a, &reliabilityBody{parts: reliabilitySSE(event)}, func(ChatStreamChunk) error { return nil })
				var api *APIError
				if !errors.As(err, &api) || api.Message != "boom" || errors.As(err, &interrupted) {
					t.Fatalf("provider error reclassified: %T %v", err, err)
				}
			}
		})
	}
}

func TestStreamReliabilityChoicesAndTrailingUsage(t *testing.T) {
	for _, name := range []string{"chat", "fim"} {
		for _, all := range []bool{false, true} {
			t.Run(name+map[bool]string{true: "/all", false: "/unfinished"}[all], func(t *testing.T) {
				first := `{"id":"r","choices":[{"index":0,"finish_reason":"stop"},{"index":1}]}`
				events := []string{first}
				if all {
					events = append(events, `{"choices":[{"index":1,"finish_reason":"length"}]}`)
				}
				if name == "chat" {
					events = append(events, `{"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}`)
				}
				var acc ChatStreamAccumulator
				body := &reliabilityBody{parts: reliabilitySSE(events...)}
				err, _ := reliabilityRun(reliabilityAdapter{name: name, protocol: ProtocolChat}, body, func(ch ChatStreamChunk) error { acc.Add(ch); return nil })
				if all && err != nil {
					t.Fatal(err)
				}
				if !all && !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Fatalf("unfinished choice accepted: %v", err)
				}
				if name == "chat" && (acc.Usage() == nil || acc.Usage().TotalTokens != 5) {
					t.Fatalf("trailing usage lost: %+v", acc.Usage())
				}
			})
		}
	}
}

func TestStreamReliabilityLocalFlushCallbackPrecedence(t *testing.T) {
	for _, cause := range []error{nil, errors.New("transport read failure")} {
		sentinel := errors.New("flush callback")
		body := &reliabilityBody{parts: reliabilitySSE(`{"id":"r","choices":[{"index":0,"delta":{"content":"<thi"}}]}`), cause: cause}
		tr := &reliabilityTransport{body: body}
		c := New("k").WithLocalURL("http://stream.invalid").WithLocalProtocol(ProtocolChat).WithHTTPClient(&http.Client{Transport: tr}).WithRetry(3)
		// Pin discovery state to keep this test about delivery, not model probing.
		c.modelsLoaded = true
		c.localModels = map[string]struct{}{"m": {}}
		var seen strings.Builder
		err := c.Chat().Model("m").User("q").Stream(func(ch ChatStreamChunk) error {
			for _, choice := range ch.Choices {
				if choice.Delta.Content != "" {
					seen.WriteString(choice.Delta.Content)
					return sentinel
				}
			}
			return nil
		})
		if err != sentinel {
			t.Fatalf("flush lost precedence over %v: %T %v", cause, err, err)
		}
		if seen.String() != "<thi" {
			t.Fatalf("flush content=%q", seen.String())
		}
		if tr.calls != 1 || body.closes != 1 {
			t.Fatalf("requests=%d closes=%d", tr.calls, body.closes)
		}
	}
}

func TestStreamReliabilityFinishRequiresCleanEOF(t *testing.T) {
	cause := errors.New("read after finish failed")
	for _, name := range []string{"chat", "fim"} {
		t.Run(name, func(t *testing.T) {
			finish := reliabilityChatFinish
			if name == "fim" {
				finish = reliabilityFIMFinish
			}
			body := &reliabilityBody{parts: reliabilitySSE(finish), cause: cause}
			err, calls := reliabilityRun(reliabilityAdapter{name: name, protocol: ProtocolChat}, body, func(ChatStreamChunk) error { return nil })
			var interrupted *StreamInterruptedError
			if !errors.As(err, &interrupted) || !errors.Is(err, cause) {
				t.Fatalf("finish concealed read failure: %T %v", err, err)
			}
			if !interrupted.ChunksDelivered || interrupted.ResponseID != "r" || calls != 1 {
				t.Fatalf("metadata=%+v requests=%d", interrupted, calls)
			}
		})
	}
}

func TestStreamReliabilityNativeTerminalStopsBeforeTrailingData(t *testing.T) {
	for _, a := range reliabilityAdapters()[2:] {
		for _, terminal := range []string{a.terminal, `{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}`} {
			if a.name == "anthropic" && terminal != a.terminal {
				continue
			}
			t.Run(a.name+"/"+terminal, func(t *testing.T) {
				events := append(append([]string{}, a.prefix...), terminal)
				body := &reliabilityBody{parts: reliabilitySSE(append(events, "{", a.terminal)...), cause: errors.New("must not read")}
				var acc ChatStreamAccumulator
				err, calls := reliabilityRun(a, body, func(ch ChatStreamChunk) error { acc.Add(ch); return nil })
				if err != nil {
					t.Fatal(err)
				}
				if body.reads != len(events) || len(body.parts) != 2 || calls != 1 {
					t.Fatalf("post-terminal activity: reads=%d pending=%d requests=%d", body.reads, len(body.parts), calls)
				}
				if acc.FinishReason() == "" {
					t.Fatal("missing terminal finish")
				}
				if terminal == a.terminal && (acc.Usage() == nil || acc.Usage().TotalTokens != 5) {
					t.Fatalf("terminal usage=%+v", acc.Usage())
				}
			})
		}
	}
}

func TestStreamReliabilityContextIdentity(t *testing.T) {
	for _, cause := range []error{context.Canceled, context.DeadlineExceeded} {
		for _, a := range reliabilityAdapters() {
			t.Run(a.name+"/"+cause.Error(), func(t *testing.T) {
				err, calls := reliabilityRun(a, &reliabilityBody{parts: reliabilitySSE(a.prefix...), cause: cause}, func(ChatStreamChunk) error { return nil })
				if err != cause || calls != 1 {
					t.Fatalf("context error=%T %v requests=%d", err, err, calls)
				}
			})
		}
	}
}
