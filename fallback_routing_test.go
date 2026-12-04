package ds4_test

import (
	"testing"

	"github.com/Cyvadra/ds4"
)

const fallbackChatReply = `{"choices":[{"message":{"role":"assistant","content":"chat"}}]}`

func TestRouting_SamplingFallsBackToChatWhenMessagesAutoDetected(t *testing.T) {
	for name, apply := range map[string]func(*ds4.ChatBuilder) *ds4.ChatBuilder{
		"temperature":      func(b *ds4.ChatBuilder) *ds4.ChatBuilder { return b.Temperature(0.3) },
		"zero-temperature": func(b *ds4.ChatBuilder) *ds4.ChatBuilder { return b.Temperature(0) },
		"top-p":            func(b *ds4.ChatBuilder) *ds4.ChatBuilder { return b.TopP(0.5) },
	} {
		t.Run(name, func(t *testing.T) {
			ps := newProtocolServer(t, map[string]string{"/v1/messages": probeAnthropicReply, "/chat/completions": fallbackChatReply})
			client := ds4.New("k").WithBaseURL(ps.URL)
			resp, err := apply(client.Chat().Model("m").User("q")).Do()
			if err != nil || resp.Content() != "chat" {
				t.Fatalf("want Chat fallback: %v %+v", err, resp)
			}
			if ps.count("/chat/completions") != 1 {
				t.Errorf("chat hits = %d", ps.count("/chat/completions"))
			}
		})
	}
}

func TestRouting_NoSamplingStaysOnMessages(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/v1/messages": probeAnthropicReply, "/chat/completions": fallbackChatReply})
	client := ds4.New("k").WithBaseURL(ps.URL)
	if _, err := client.Chat().Model("m").User("q").Do(); err != nil {
		t.Fatal(err)
	}
	if ps.count("/chat/completions") != 0 {
		t.Error("request without sampling must stay on Messages")
	}
}

func TestRouting_PinnedMessagesKeepsSamplingOmission(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/v1/messages": probeAnthropicReply, "/chat/completions": fallbackChatReply})
	client := ds4.New("k").WithBaseURL(ps.URL).WithOfficialProtocol(ds4.ProtocolAnthropic)
	if _, err := client.Chat().Model("m").User("q").Temperature(0.3).Do(); err != nil {
		t.Fatal(err)
	}
	if ps.count("/chat/completions") != 0 {
		t.Error("a pinned protocol must never fall back")
	}
}

func TestRouting_AnthropicSlotDetectedResponsesFallsBackToChat(t *testing.T) {
	for name, apply := range map[string]func(*ds4.ChatBuilder) *ds4.ChatBuilder{
		"stop":     func(b *ds4.ChatBuilder) *ds4.ChatBuilder { return b.Stop("END") },
		"thinking": func(b *ds4.ChatBuilder) *ds4.ChatBuilder { return b.Thinking(false) },
	} {
		t.Run(name, func(t *testing.T) {
			ps := newProtocolServer(t, map[string]string{"/responses": probeResponsesReply, "/chat/completions": fallbackChatReply})
			client := ds4.New("k").WithBaseURL(emptyOfficialModelsServer(t).URL).
				WithAnthropicURL(ps.URL).WithAnthropicModels("m")
			resp, err := apply(client.Chat().Model("m").User("q")).Do()
			if err != nil || resp.Content() != "chat" {
				t.Fatalf("want Chat fallback: %v %+v", err, resp)
			}
		})
	}
}

func TestRouting_AnthropicSlotPinnedResponsesDoesNotFallBack(t *testing.T) {
	ps := newProtocolServer(t, map[string]string{"/responses": probeResponsesReply, "/chat/completions": fallbackChatReply})
	client := ds4.New("k").WithBaseURL(emptyOfficialModelsServer(t).URL).
		WithAnthropicURL(ps.URL).WithAnthropicModels("m").WithAnthropicProtocol(ds4.ProtocolResponses)
	if _, err := client.Chat().Model("m").User("q").Stop("END").Do(); err == nil {
		t.Fatal("pinned Responses must reject Stop instead of falling back")
	}
	if ps.count("/chat/completions") != 0 {
		t.Error("pinned route reached Chat")
	}
}
