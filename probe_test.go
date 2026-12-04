package ds4_test

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/Cyvadra/ds4"
)

const (
	probeAnthropicReply = `{"id":"msg_p","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`
	probeResponsesReply = `{"id":"resp_1","object":"response","model":"m","status":"completed","output":[` +
		`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"thinking"}]},` +
		`{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"42"}]},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"id\":37}"}],` +
		`"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15,"input_tokens_details":{"cached_tokens":4}}}`
)

// protocolServer serves /models and the given endpoint paths; every other path
// is a 404. hits records "path|auth-header-kind" for each request.
type protocolServer struct {
	*httptest.Server
	mu     sync.Mutex
	hits   []string
	bodies map[string][]map[string]any
}

func newProtocolServer(t *testing.T, replies map[string]string) *protocolServer {
	t.Helper()
	ps := &protocolServer{bodies: map[string][]map[string]any{}}
	ps.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		kind := "none"
		switch {
		case r.Header.Get("x-api-key") != "":
			kind = "x-api-key"
		case strings.HasPrefix(r.Header.Get("Authorization"), "Bearer "):
			kind = "bearer"
		}
		ps.mu.Lock()
		ps.hits = append(ps.hits, r.URL.Path+"|"+kind)
		ps.mu.Unlock()
		if r.URL.Path == "/models" {
			fmt.Fprint(w, `{"data":[{"id":"m"}]}`)
			return
		}
		reply, ok := replies[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		var body map[string]any
		data, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(data, &body)
		ps.mu.Lock()
		ps.bodies[r.URL.Path] = append(ps.bodies[r.URL.Path], body)
		ps.mu.Unlock()
		fmt.Fprint(w, reply)
	}))
	t.Cleanup(ps.Close)
	return ps
}

func (ps *protocolServer) count(prefix string) int {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	n := 0
	for _, hit := range ps.hits {
		if strings.HasPrefix(hit, prefix) {
			n++
		}
	}
	return n
}

func TestProbe_PrefersAnthropicAtRoot(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{
		"/v1/messages": probeAnthropicReply,
		"/responses":   probeResponsesReply,
	})
	client := ds4.New("k").WithBaseURL(ps.URL)
	if got := client.Protocols()["official"]; got != ds4.ProtocolAnthropic {
		t.Fatalf("protocol = %v, want anthropic", got)
	}
	resp, err := client.Chat().Model("m").User("q").Do()
	if err != nil || resp.Content() != "hi" {
		t.Fatalf("chat over anthropic: %v %+v", err, resp)
	}
	if ps.count("/responses") != 0 {
		t.Error("Responses must not be probed once Anthropic works")
	}
	if ps.count("/v1/messages|x-api-key") != 2 { // probe + chat
		t.Errorf("hits = %v", ps.hits)
	}
}

func TestProbe_AnthropicUnderPrefix(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/anthropic/v1/messages": probeAnthropicReply})
	client := ds4.New("k").WithBaseURL(ps.URL)
	if got := client.Protocols()["official"]; got != ds4.ProtocolAnthropic {
		t.Fatalf("protocol = %v, want anthropic", got)
	}
	if _, err := client.Chat().Model("m").User("q").Do(); err != nil {
		t.Fatal(err)
	}
	if ps.count("/anthropic/v1/messages") != 2 {
		t.Errorf("chat must reuse the probed path: %v", ps.hits)
	}
}

func TestProbe_FallsBackToResponses(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/responses": probeResponsesReply})
	client := ds4.New("k").WithBaseURL(ps.URL)
	if got := client.Protocols()["official"]; got != ds4.ProtocolResponses {
		t.Fatalf("protocol = %v, want responses", got)
	}
	resp, err := client.Chat().Model("m").System("be brief").User("q").MaxTokens(50).ThinkingMode().Do()
	if err != nil {
		t.Fatal(err)
	}
	if resp.Content() != "42" || resp.ReasoningContent() != "thinking" || resp.FinishReason() != ds4.FinishReasonToolCalls {
		t.Fatalf("unexpected response: %+v", resp)
	}
	if calls := resp.ToolCalls(); len(calls) != 1 || calls[0].ID != "call_1" || calls[0].Function.Arguments != `{"id":37}` {
		t.Fatalf("tool calls: %+v", calls)
	}
	if u := resp.Usage; u.PromptTokens != 10 || u.PromptCacheHitTokens != 4 || u.PromptCacheMissTokens != 6 || u.TotalTokens != 15 {
		t.Fatalf("usage: %+v", u)
	}
	bodies := ps.bodies["/responses"]
	body := bodies[len(bodies)-1]
	if body["instructions"] != "be brief" || body["max_output_tokens"] != float64(50) || body["store"] != false {
		t.Errorf("request body: %v", body)
	}
	input, _ := json.Marshal(body["input"])
	if string(input) != `[{"content":[{"text":"q","type":"input_text"}],"role":"user","type":"message"}]` {
		t.Errorf("input = %s", input)
	}
}

func TestProbe_FallsBackToChat(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/chat/completions": `{"choices":[{"message":{"role":"assistant","content":"chat"}}]}`})
	client := ds4.New("k").WithBaseURL(ps.URL)
	if got := client.Protocols()["official"]; got != ds4.ProtocolChat {
		t.Fatalf("protocol = %v, want chat", got)
	}
	resp, err := client.Chat().Model("m").User("q").Do()
	if err != nil || resp.Content() != "chat" {
		t.Fatalf("%v %+v", err, resp)
	}
	if ps.count("/chat/completions|bearer") != 1 {
		t.Errorf("hits = %v", ps.hits)
	}
}

func TestProbe_ChatShapedReplyIsNotAnthropic(t *testing.T) {
	// A server that answers every path with a chat completion must not be
	// mistaken for an Anthropic or Responses server.
	ps := newProtocolServer(t, map[string]string{
		"/v1/messages":      `{"choices":[]}`,
		"/responses":        `{"choices":[]}`,
		"/chat/completions": `{"choices":[{"message":{"role":"assistant","content":"chat"}}]}`,
	})
	if got := ds4.New("k").WithBaseURL(ps.URL).Protocols()["official"]; got != ds4.ProtocolChat {
		t.Fatalf("protocol = %v, want chat", got)
	}
}

func TestProbe_ReprobeOnlyOnPing(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/v1/messages": probeAnthropicReply})
	client := ds4.New("k").WithBaseURL(ps.URL)
	client.Protocols()
	if _, err := client.Chat().Model("unknown").User("q").Do(); err == nil {
		t.Fatal("expected unknown model error")
	}
	if n := ps.count("/v1/messages"); n != 1 {
		t.Fatalf("forced refresh re-probed: %d probes", n)
	}
	if err := client.Ping(); err != nil {
		t.Fatal(err)
	}
	if n := ps.count("/v1/messages"); n != 2 {
		t.Fatalf("Ping must re-probe: %d probes", n)
	}
}

func TestProbe_PinnedProtocolSkipsProbing(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{
		"/v1/messages":      probeAnthropicReply,
		"/chat/completions": `{"choices":[{"message":{"role":"assistant","content":"chat"}}]}`,
	})
	client := ds4.New("k").WithBaseURL(ps.URL).WithOfficialProtocol(ds4.ProtocolChat)
	resp, err := client.Chat().Model("m").User("q").Do()
	if err != nil || resp.Content() != "chat" {
		t.Fatalf("%v %+v", err, resp)
	}
	if ps.count("/v1/messages") != 0 {
		t.Errorf("pinned protocol must not probe: %v", ps.hits)
	}
}

func TestProbe_UnsupportedFeatureFallsBackToChat(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{
		"/v1/messages":      probeAnthropicReply,
		"/chat/completions": `{"choices":[{"message":{"role":"assistant","content":"chat"}}]}`,
	})
	client := ds4.New("k").WithBaseURL(ps.URL)
	resp, err := client.Chat().Model("m").User("q").JSONMode().Do()
	if err != nil || resp.Content() != "chat" {
		t.Fatalf("JSON mode should use chat completions: %v %+v", err, resp)
	}
}

func TestProbe_UnreachableServerKeepsLegacyProtocol(t *testing.T) {
	ps := newProtocolServer(t, nil)
	url := ps.URL
	client := ds4.New("k").WithBaseURL(url)
	if err := client.Ping(); err != nil {
		t.Fatal(err)
	}
	ps.Close() // probes now fail at transport level
	if got := client.Protocols()["official"]; got != ds4.ProtocolChat {
		t.Fatalf("protocol = %v, want legacy chat", got)
	}
}

func TestResponses_Stream(t *testing.T) {
	events := []string{
		`{"type":"response.created","response":{"id":"resp_1","model":"m"}}`,
		`{"type":"response.reasoning_summary_text.delta","delta":"hm"}`,
		`{"type":"response.output_text.delta","delta":"4"}`,
		`{"type":"response.output_text.delta","delta":"2"}`,
		`{"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","call_id":"call_1","name":"lookup"}}`,
		`{"type":"response.function_call_arguments.delta","output_index":2,"delta":"{\"id\":"}`,
		`{"type":"response.function_call_arguments.delta","output_index":2,"delta":"37}"}`,
		`{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":2}}}`,
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			fmt.Fprint(w, `{"data":[{"id":"m"}]}`)
		case "/responses":
			var body map[string]any
			data, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(data, &body)
			if body["stream"] != true {
				fmt.Fprint(w, probeResponsesReply)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			for _, event := range events {
				fmt.Fprintf(w, "data: %s\n\n", event)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	client := ds4.New("k").WithBaseURL(server.URL)
	var acc ds4.ChatStreamAccumulator
	err := client.Chat().Model("m").User("q").IncludeStreamUsage().Stream(func(chunk ds4.ChatStreamChunk) error {
		acc.Add(chunk)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	message := acc.Message()
	if message.Content != "42" || message.ReasoningContent != "hm" || acc.FinishReason() != ds4.FinishReasonToolCalls {
		t.Fatalf("unexpected message: %+v finish=%q", message, acc.FinishReason())
	}
	if len(message.ToolCalls) != 1 || message.ToolCalls[0].ID != "call_1" || message.ToolCalls[0].Function.Arguments != `{"id":37}` {
		t.Fatalf("tool calls: %+v", message.ToolCalls)
	}
	if u := acc.Usage(); u == nil || u.PromptTokens != 3 || u.CompletionTokens != 2 {
		t.Fatalf("usage: %+v", u)
	}
}

func TestResponses_ToolRoundTripRequest(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/responses": probeResponsesReply})
	client := ds4.New("k").WithBaseURL(ps.URL)
	tool := ds4.NewFunction("lookup", "Look up", map[string]any{"type": "object"})
	_, err := client.Chat().Model("m").User("q").
		AddMessage(ds4.Message{Role: ds4.RoleAssistant, ToolCalls: []ds4.ToolCall{{ID: "call_1", Type: "function", Function: ds4.FunctionCall{Name: "lookup", Arguments: `{"id":1}`}}}}).
		ToolResult("call_1", "found").
		Tool(tool).ToolChoice("required").Do()
	if err != nil {
		t.Fatal(err)
	}
	bodies := ps.bodies["/responses"]
	body := bodies[len(bodies)-1]
	input, _ := json.Marshal(body["input"])
	for _, fragment := range []string{
		`{"arguments":"{\"id\":1}","call_id":"call_1","name":"lookup","type":"function_call"}`,
		`{"call_id":"call_1","output":"found","type":"function_call_output"}`,
	} {
		if !strings.Contains(string(input), fragment) {
			t.Errorf("input %s missing %s", input, fragment)
		}
	}
	tools, _ := json.Marshal(body["tools"])
	if string(tools) != `[{"description":"Look up","name":"lookup","parameters":{"type":"object"},"strict":false,"type":"function"}]` || body["tool_choice"] != "required" {
		t.Errorf("tools = %s, tool_choice = %v", tools, body["tool_choice"])
	}
}
