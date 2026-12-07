package ds4

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func anthropicToolEvents(blocks ...string) []string {
	events := []string{reliabilityAnthStart}
	events = append(events, blocks...)
	return append(events, `{"type":"message_delta","delta":{"stop_reason":"tool_use"}}`, reliabilityAnthStop)
}

func toolStart(index int, id, input string) string {
	field := ""
	if input != "" {
		field = `,"input":` + input
	}
	return `{"type":"content_block_start","index":` + string(rune('0'+index)) + `,"content_block":{"type":"tool_use","id":"` + id + `","name":"f"` + field + `}}`
}

func toolDelta(index int, partial string) string {
	data, _ := json.Marshal(partial)
	return `{"type":"content_block_delta","index":` + string(rune('0'+index)) + `,"delta":{"type":"input_json_delta","partial_json":` + string(data) + `}}`
}

func runAnthropicTools(t *testing.T, events []string) (ChatStreamAccumulator, error) {
	t.Helper()
	var acc ChatStreamAccumulator
	body := &reliabilityBody{parts: reliabilitySSE(events...)}
	err, _ := reliabilityRun(reliabilityAdapter{name: "anthropic", protocol: ProtocolAnthropic}, body,
		func(c ChatStreamChunk) error { acc.Add(c); return nil })
	return acc, err
}

func nativeToolInputs(t *testing.T, acc ChatStreamAccumulator) []string {
	t.Helper()
	var blocks []struct {
		Type  string          `json:"type"`
		Input json.RawMessage `json:"input"`
	}
	if err := json.Unmarshal(acc.Message().anthropicContent, &blocks); err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, b := range blocks {
		if b.Type == "tool_use" {
			out = append(out, string(b.Input))
		}
	}
	return out
}

func TestAnthropicToolInputAssembly(t *testing.T) {
	cases := map[string]struct {
		events []string
		want   []string
	}{
		"initial only":         {anthropicToolEvents(toolStart(0, "a", `{"x":1}`)), []string{`{"x":1}`}},
		"initial empty":        {anthropicToolEvents(toolStart(0, "a", `{}`)), []string{`{}`}},
		"missing input":        {anthropicToolEvents(toolStart(0, "a", "")), []string{`{}`}},
		"deltas over {}":       {anthropicToolEvents(toolStart(0, "a", `{}`), toolDelta(0, `{"id":`), toolDelta(0, `1}`)), []string{`{"id":1}`}},
		"deltas authoritative": {anthropicToolEvents(toolStart(0, "a", `{"old":1}`), toolDelta(0, `{"new":2}`)), []string{`{"new":2}`}},
		"interleaved": {anthropicToolEvents(toolStart(0, "a", `{}`), toolStart(1, "b", `{"y":2}`), toolDelta(0, `{"x":`), toolDelta(0, `1}`)),
			[]string{`{"x":1}`, `{"y":2}`}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			acc, err := runAnthropicTools(t, tc.events)
			if err != nil {
				t.Fatal(err)
			}
			calls := acc.Message().ToolCalls
			native := nativeToolInputs(t, acc)
			if len(calls) != len(tc.want) || len(native) != len(tc.want) {
				t.Fatalf("calls=%+v native=%q", calls, native)
			}
			for i, want := range tc.want {
				if calls[i].Function.Arguments != want || native[i] != want {
					t.Fatalf("tool %d: public=%q native=%q want %q", i, calls[i].Function.Arguments, native[i], want)
				}
			}
		})
	}
}

func TestAnthropicToolInputRejected(t *testing.T) {
	cases := map[string][]string{
		"incomplete":       anthropicToolEvents(toolStart(0, "a", `{}`), toolDelta(0, `{"x":`)),
		"non-object delta": anthropicToolEvents(toolStart(0, "a", `{}`), toolDelta(0, `[1]`)),
		"non-object start": anthropicToolEvents(toolStart(0, "a", `"s"`)),
		"unknown block":    anthropicToolEvents(toolDelta(3, `{}`)),
		"non-tool block": anthropicToolEvents(`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			toolDelta(0, `{}`)),
	}
	for name, events := range cases {
		t.Run(name, func(t *testing.T) {
			acc, err := runAnthropicTools(t, events)
			var interrupted *StreamInterruptedError
			if err == nil || errors.As(err, &interrupted) {
				t.Fatalf("want protocol error, got %v", err)
			}
			if len(acc.Message().anthropicContent) != 0 {
				t.Fatal("finalized replay content emitted for invalid input")
			}
		})
	}
}

func TestAnthropicToolInputCallbackError(t *testing.T) {
	sentinel := errors.New("stop")
	body := &reliabilityBody{parts: reliabilitySSE(anthropicToolEvents(toolStart(0, "a", `{"x":1}`))...)}
	err, _ := reliabilityRun(reliabilityAdapter{name: "anthropic", protocol: ProtocolAnthropic}, body, func(c ChatStreamChunk) error {
		for _, ch := range c.Choices {
			for _, tc := range ch.Delta.ToolCalls {
				if strings.Contains(tc.Function.Arguments, "x") {
					return sentinel
				}
			}
		}
		return nil
	})
	if err != sentinel {
		t.Fatalf("callback identity lost: %v", err)
	}
}

// A response cut off by max_tokens may end inside a tool's input. That is a
// normal "length" finish: the stream completes and the native replay uses {}.
func TestAnthropicToolInputTruncatedByMaxTokens(t *testing.T) {
	events := []string{reliabilityAnthStart, toolStart(0, "a", `{}`), toolDelta(0, `{"id":`),
		`{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}`, reliabilityAnthStop}
	acc, err := runAnthropicTools(t, events)
	if err != nil {
		t.Fatal(err)
	}
	if acc.FinishReason() != "length" {
		t.Fatalf("finish = %q", acc.FinishReason())
	}
	if native := nativeToolInputs(t, acc); len(native) != 1 || native[0] != `{}` {
		t.Fatalf("native = %q", native)
	}
}
