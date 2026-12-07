package ds4

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
)

const regressionResponsesOutput = `[{"type":"reasoning","id":"r1","encrypted_content":"secret","summary":[{"type":"summary_text","text":"think"}],"future":{"x":1}},{"type":"message","id":"m1","role":"assistant","content":[{"type":"output_text","text":"before","annotations":[]}]},{"type":"function_call","id":"f1","call_id":"c1","name":"lookup","arguments":"{}","status":"completed"},{"type":"reasoning","id":"r2","encrypted_content":"more","summary":[]},{"type":"message","id":"m2","role":"assistant","content":[{"type":"output_text","text":"after"}]},{"type":"future_item","payload":{"encrypted":"opaque"}}]`

func assertResponsesContinuation(t *testing.T, message Message) {
	t.Helper()
	builder := New("k").Chat().User("q").AppendResponse(&ChatResponse{Choices: []Choice{{Message: message}}}).ToolResult("c1", "found")
	req, err := builder.Build()
	if err != nil {
		t.Fatal(err)
	}
	body, err := toResponsesRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(body.Input)
	if err != nil {
		t.Fatal(err)
	}
	var actual, expected []any
	if err := json.Unmarshal(data, &actual); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(regressionResponsesOutput), &expected); err != nil {
		t.Fatal(err)
	}
	if len(actual) != len(expected)+2 || !reflect.DeepEqual(actual[1:len(actual)-1], expected) {
		t.Fatalf("raw output changed or duplicated: %s", data)
	}
	last := actual[len(actual)-1].(map[string]any)
	if last["type"] != "function_call_output" || last["call_id"] != "c1" {
		t.Fatalf("tool result: %v", last)
	}
	public, _ := json.Marshal(message)
	var fields map[string]any
	_ = json.Unmarshal(public, &fields)
	if _, exists := fields["responsesOutput"]; exists {
		t.Fatal("private output leaked")
	}
}

func TestResponsesRegressionNonstreamContinuation(t *testing.T) {
	var response responsesResponse
	if err := json.Unmarshal([]byte(`{"status":"completed","output":`+regressionResponsesOutput+`}`), &response); err != nil {
		t.Fatal(err)
	}
	result := fromResponsesResponse(&response)
	if result.Content() != "beforeafter" || len(result.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("projection: %+v", result)
	}
	assertResponsesContinuation(t, result.Choices[0].Message)
}

func TestResponsesRegressionStreamContinuation(t *testing.T) {
	for _, terminal := range []bool{false, true} {
		t.Run(fmt.Sprint("terminal=", terminal), func(t *testing.T) {
			var items []json.RawMessage
			_ = json.Unmarshal([]byte(regressionResponsesOutput), &items)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintln(w, `data: {"type":"response.created","response":{"id":"r","model":"m"}}`)
				fmt.Fprintln(w)
				fmt.Fprintln(w, `data: {"type":"response.output_text.delta","delta":"beforeafter"}`)
				fmt.Fprintln(w)
				fmt.Fprintln(w, `data: {"type":"response.reasoning_summary_text.delta","delta":"think"}`)
				fmt.Fprintln(w)
				fmt.Fprintln(w, `data: {"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","call_id":"c1","name":"lookup"}}`)
				fmt.Fprintln(w)
				fmt.Fprintln(w, `data: {"type":"response.function_call_arguments.delta","output_index":2,"delta":"{}"}`)
				fmt.Fprintln(w)
				// Complete items deliberately arrive out of index order.
				for i := len(items) - 1; i >= 0; i-- {
					raw := items[i]
					if terminal {
						raw = json.RawMessage(`{"type":"future_item","stale":true}`)
					}
					fmt.Fprintf(w, "data: {\"type\":\"response.output_item.done\",\"output_index\":%d,\"item\":%s}\n\n", i, raw)
				}
				output := ""
				if terminal {
					output = `,"output":` + regressionResponsesOutput
				}
				fmt.Fprintf(w, "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"%s}}\n\n", output)
			}))
			defer server.Close()
			builder := New("k").Chat()
			var acc ChatStreamAccumulator
			err := builder.streamResponses(context.Background(), backend{baseURL: server.URL, apiKey: "k", protocol: ProtocolResponses, path: "/responses"}, &ChatRequest{Model: "m"}, func(chunk ChatStreamChunk) error { acc.Add(chunk); return nil })
			if err != nil {
				t.Fatal(err)
			}
			message := acc.Message()
			if message.Content != "beforeafter" || message.ReasoningContent != "think" || len(message.ToolCalls) != 1 || message.ToolCalls[0].Function.Arguments != "{}" {
				t.Fatalf("stream projection: %+v", message)
			}
			assertResponsesContinuation(t, message)
		})
	}
}

func TestResponsesRegressionStrictSamplingAndThinking(t *testing.T) {
	for _, strict := range []bool{false, true} {
		zero, p := 0.0, 0.75
		req := &ChatRequest{Temperature: &zero, TopP: &p, Tools: []Tool{{Function: Function{Name: "lookup", Strict: strict}}}}
		body, err := toResponsesRequest(req)
		if err != nil {
			t.Fatal(err)
		}
		data, _ := json.Marshal(body)
		var wire map[string]any
		_ = json.Unmarshal(data, &wire)
		tool := wire["tools"].([]any)[0].(map[string]any)
		if value, exists := tool["strict"]; !exists || value != strict {
			t.Fatalf("strict: %s", data)
		}
		if wire["temperature"] != zero || wire["top_p"] != p {
			t.Fatalf("sampling: %s", data)
		}
		if _, exists := wire["include"]; exists {
			t.Fatal("unexpected include")
		}
	}
	body, _ := toResponsesRequest(&ChatRequest{})
	data, _ := json.Marshal(body)
	var wire map[string]any
	_ = json.Unmarshal(data, &wire)
	if _, exists := wire["temperature"]; exists {
		t.Fatal("unset temperature emitted")
	}
	if _, exists := wire["top_p"]; exists {
		t.Fatal("unset top_p emitted")
	}
	for _, effort := range []string{"", EffortHigh} {
		if _, err := toResponsesRequest(&ChatRequest{Thinking: &Thinking{Type: "disabled"}, ReasoningEffort: effort}); err == nil {
			t.Fatalf("disabled thinking accepted with effort %q", effort)
		}
	}
}

// Providers such as DeepSeek return reasoning as reasoning_text content with an
// empty summary; a non-streamed response must still expose it.
func TestResponsesNonstreamReasoningText(t *testing.T) {
	cases := map[string]struct{ item, want string }{
		"reasoning_text": {`{"type":"reasoning","content":[{"type":"reasoning_text","text":"raw"}],"summary":[]}`, "raw"},
		"summary":        {`{"type":"reasoning","summary":[{"type":"summary_text","text":"sum"}]}`, "sum"},
		"summary wins":   {`{"type":"reasoning","content":[{"type":"reasoning_text","text":"raw"}],"summary":[{"type":"summary_text","text":"sum"}]}`, "sum"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var resp responsesResponse
			body := `{"status":"completed","output":[` + tc.item + `,{"type":"message","content":[{"type":"output_text","text":"42"}]}]}`
			if err := json.Unmarshal([]byte(body), &resp); err != nil {
				t.Fatal(err)
			}
			got := fromResponsesResponse(&resp)
			if got.ReasoningContent() != tc.want || got.Content() != "42" {
				t.Fatalf("reasoning=%q content=%q", got.ReasoningContent(), got.Content())
			}
		})
	}
}
