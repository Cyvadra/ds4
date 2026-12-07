// Command ds4check exercises a real DeepSeek, OpenAI-compatible, or
// Anthropic Messages deployment.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/Cyvadra/ds4"
)

type check func(context.Context, *ds4.Client, string) (string, error)

type checkResult struct {
	name string
	err  error
}

func main() {
	apiKey := flag.String("api-key", os.Getenv("DEEPSEEK_API_KEY"), "DeepSeek API key")
	baseURL := flag.String("base-url", os.Getenv("DEEPSEEK_BASE_URL"), "official API base URL")
	localURL := flag.String("local-url", os.Getenv("DS4_LOCAL_URL"), "local OpenAI-compatible API base URL")
	localKey := flag.String("local-key", os.Getenv("DS4_LOCAL_KEY"), "local API key")
	anthropicURL := flag.String("anthropic-url", os.Getenv("DS4_ANTHROPIC_URL"), "Anthropic Messages API base URL, without /v1")
	anthropicKey := flag.String("anthropic-key", envOr("DS4_ANTHROPIC_KEY", os.Getenv("ANTHROPIC_API_KEY")), "Anthropic backend API key")
	anthropicWorkspace := flag.String("anthropic-workspace", os.Getenv("DS4_ANTHROPIC_WORKSPACE"), "anthropic-workspace-id header for keys not scoped to a workspace")
	anthropicModels := flag.String("anthropic-models", os.Getenv("DS4_ANTHROPIC_MODELS"), "comma-separated models served by the Anthropic backend; skips /v1/models discovery")
	protocol := flag.String("protocol", envOr("DS4_PROTOCOL", "auto"), "protocol for every provider: auto (probe anthropic, responses, chat), anthropic, responses, or chat")
	model := flag.String("model", os.Getenv("DS4_MODEL"), "model to test (required)")
	tests := flag.String("tests", "models,chat,json,stream,tools", "comma-separated checks: models,chat,json,stream,tools,thinking,prefix,fim,all")
	timeout := flag.Duration("timeout", 3*time.Minute, "timeout for each check")
	retries := flag.Int("retries", 1, "retry count for retryable API failures")
	flag.Parse()

	if *apiKey == "" && *localURL == "" && *anthropicURL == "" {
		fail("supply -api-key (or DEEPSEEK_API_KEY), -local-url for a local server, or -anthropic-url")
	}
	if *model == "" {
		fail("supply -model (or DS4_MODEL); this prevents unexpected billable model selection")
	}

	client := ds4.New(*apiKey).WithRetry(*retries)
	if *baseURL != "" {
		client.WithBaseURL(*baseURL)
	}
	if *localURL != "" {
		client.WithLocalKey(*localKey).WithLocalURL(*localURL).WithLocalFIM(true)
	}
	if *anthropicURL != "" {
		client.WithAnthropicKey(*anthropicKey).WithAnthropicURL(*anthropicURL).WithAnthropicWorkspace(*anthropicWorkspace)
		if *anthropicModels != "" {
			client.WithAnthropicModels(strings.Split(*anthropicModels, ",")...)
		}
	}

	if err := applyProtocol(client, *protocol); err != nil {
		fail(err.Error())
	}

	selected, err := parseChecks(*tests)
	if err != nil {
		fail(err.Error())
	}
	checks := map[string]check{
		"models":   checkModels,
		"chat":     checkChat,
		"json":     checkJSON,
		"stream":   checkStream,
		"tools":    checkTools,
		"thinking": checkThinking,
		"prefix":   checkPrefix,
		"fim":      checkFIM,
	}

	results := make([]checkResult, 0, len(selected))
	for _, name := range selected {
		ctx, cancel := context.WithTimeout(context.Background(), *timeout)
		fmt.Printf("[%s]\n", name)
		output, err := checks[name](ctx, client, *model)
		cancel()
		if output != "" {
			fmt.Println(output)
		}
		fmt.Println()
		results = append(results, checkResult{name: name, err: err})
	}

	failed := false
	fmt.Println("Results:")
	for _, result := range results {
		if errors.Is(result.err, errSkip) {
			fmt.Printf("[%s] SKIP: %v\n", result.name, result.err)
			continue
		}
		if result.err != nil {
			failed = true
			fmt.Printf("[%s] FAIL: %v\n", result.name, result.err)
			continue
		}
		fmt.Printf("[%s] PASS\n", result.name)
	}
	if failed {
		os.Exit(1)
	}
}

func parseChecks(value string) ([]string, error) {
	available := []string{"models", "chat", "json", "stream", "tools", "thinking", "prefix", "fim"}
	seen := make(map[string]bool)
	var selected []string
	for _, name := range strings.Split(value, ",") {
		name = strings.TrimSpace(strings.ToLower(name))
		if name == "all" {
			return available, nil
		}
		found := false
		for _, availableName := range available {
			if name == availableName {
				found = true
				if !seen[name] {
					selected = append(selected, name)
					seen[name] = true
				}
			}
		}
		if !found {
			return nil, fmt.Errorf("unknown check %q", name)
		}
	}
	if len(selected) == 0 {
		return nil, fmt.Errorf("at least one check is required")
	}
	return selected, nil
}

// responsesPinned is set when -protocol responses is used. That protocol
// cannot express Thinking(false), so checks that do not exercise reasoning
// leave thinking at the server default instead.
var responsesPinned, anthropicPinned bool

// budget scales a token limit for protocols where thinking cannot be disabled,
// so reasoning does not consume the whole allowance before the answer.
func budget(n int) int {
	if responsesPinned {
		return n * 16
	}
	return n
}

// errSkip marks a check the pinned protocol cannot express; it is reported as
// SKIP and does not fail the run.
var errSkip = errors.New("not supported on this protocol")

// noThinking disables thinking for checks that do not exercise reasoning,
// unless the pinned protocol cannot express it.
func noThinking(b *ds4.ChatBuilder) *ds4.ChatBuilder {
	if responsesPinned {
		return b
	}
	return b.Thinking(false)
}

func applyProtocol(client *ds4.Client, value string) error {
	var p ds4.Protocol
	switch strings.ToLower(value) {
	case "auto", "":
		return nil
	case "anthropic":
		p = ds4.ProtocolAnthropic
	case "responses":
		p = ds4.ProtocolResponses
	case "chat":
		p = ds4.ProtocolChat
	default:
		return fmt.Errorf("unknown -protocol %q (want auto, anthropic, responses, or chat)", value)
	}
	responsesPinned = p == ds4.ProtocolResponses
	anthropicPinned = p == ds4.ProtocolAnthropic
	client.WithOfficialProtocol(p).WithLocalProtocol(p).WithAnthropicProtocol(p)
	return nil
}

func checkModels(ctx context.Context, client *ds4.Client, _ string) (string, error) {
	err := client.Ping()
	var out strings.Builder
	out.WriteString("Model discovery completed.")
	protocols := client.Protocols()
	for _, name := range []string{"official", "local", "anthropic"} {
		if p, ok := protocols[name]; ok {
			fmt.Fprintf(&out, "\n%s protocol: %s", name, p)
		}
	}
	return out.String(), err
}

func checkChat(ctx context.Context, client *ds4.Client, model string) (string, error) {
	response, err := noThinking(client.Chat().Model(model)).User("Reply with exactly: ds4ok").MaxTokens(budget(16)).DoWithContext(ctx)
	if err != nil {
		return "", err
	}
	output := formatChatResponse(response)
	if !strings.Contains(strings.ToLower(response.Content()), "ds4ok") {
		return output, fmt.Errorf("expected ds4ok, got %q", response.Content())
	}
	return output, nil
}

func checkJSON(ctx context.Context, client *ds4.Client, model string) (string, error) {
	if anthropicPinned {
		return "", errSkip
	}
	response, err := noThinking(client.Chat().Model(model)).JSONMode().System(`Return JSON matching {"ok": boolean}.`).User("Return JSON with ok true.").MaxTokens(budget(32)).DoWithContext(ctx)
	if err != nil {
		return "", err
	}
	output := formatChatResponse(response)
	var value struct {
		OK bool `json:"ok"`
	}
	if err := json.Unmarshal([]byte(response.Content()), &value); err != nil || !value.OK {
		return output, fmt.Errorf("expected JSON {ok:true}, got %q", response.Content())
	}
	return output, nil
}

func checkStream(ctx context.Context, client *ds4.Client, model string) (string, error) {
	var content strings.Builder
	err := noThinking(client.Chat().Model(model)).User("Reply with exactly: ds4streamok").MaxTokens(budget(16)).StreamWithContext(ctx, func(chunk ds4.ChatStreamChunk) error {
		for _, choice := range chunk.Choices {
			content.WriteString(choice.Delta.Content)
		}
		return nil
	})
	if err != nil {
		return content.String(), err
	}
	if !strings.Contains(strings.ToLower(content.String()), "ds4streamok") {
		return content.String(), fmt.Errorf("expected ds4streamok, got %q", content.String())
	}
	return content.String(), nil
}

func checkTools(ctx context.Context, client *ds4.Client, model string) (string, error) {
	tool := ds4.NewFunction("lookup_id", "Look up an integer ID", map[string]any{
		"type": "object", "properties": map[string]any{"id": map[string]any{"type": "integer"}}, "required": []string{"id"},
	})
	response, err := noThinking(client.Chat().Model(model)).Tool(tool).ToolChoice(map[string]any{"type": "function", "function": map[string]any{"name": "lookup_id"}}).User("Look up ID 37.").MaxTokens(budget(64)).DoWithContext(ctx)
	if err != nil {
		return "", err
	}
	output := formatChatResponse(response)
	if len(response.ToolCalls()) == 0 || !json.Valid([]byte(response.ToolCalls()[0].Function.Arguments)) {
		return output, fmt.Errorf("expected a tool call, got %+v", response.ToolCalls())
	}
	return output, nil
}

func checkThinking(ctx context.Context, client *ds4.Client, model string) (string, error) {
	response, err := client.Chat().Model(model).ThinkingMode().ReasoningEffort(ds4.EffortLow).User("What is 17 + 25? Give only the number in the final answer.").MaxTokens(128).DoWithContext(ctx)
	if err != nil {
		return "", err
	}
	output := formatChatResponse(response)
	if !strings.Contains(response.Content(), "42") {
		return output, fmt.Errorf("expected 42, got %q", response.Content())
	}
	if response.ReasoningContent() == "" {
		return output, fmt.Errorf("expected reasoning content, got none")
	}

	var streamedReasoning, streamedContent strings.Builder
	err = client.Chat().Model(model).ThinkingMode().ReasoningEffort(ds4.EffortLow).User("What is 17 + 25? Give only the number in the final answer.").MaxTokens(128).StreamWithContext(ctx, func(chunk ds4.ChatStreamChunk) error {
		for _, choice := range chunk.Choices {
			streamedReasoning.WriteString(choice.Delta.ReasoningContent)
			streamedContent.WriteString(choice.Delta.Content)
		}
		return nil
	})
	streamOutput := fmt.Sprintf("stream reasoning: %s\nstream content: %s", streamedReasoning.String(), streamedContent.String())
	if err != nil {
		return output + "\n" + streamOutput, err
	}
	if streamedReasoning.Len() == 0 {
		return output + "\n" + streamOutput, fmt.Errorf("expected streamed reasoning content, got none")
	}
	if !strings.Contains(streamedContent.String(), "42") {
		return output + "\n" + streamOutput, fmt.Errorf("expected streamed answer 42, got %q", streamedContent.String())
	}
	output += "\n" + streamOutput
	return output, nil
}

func checkPrefix(ctx context.Context, client *ds4.Client, model string) (string, error) {
	if responsesPinned {
		return "", errSkip
	}
	response, err := noThinking(client.Chat().Model(model)).User("Complete the arithmetic expression.").Prefix("1 + 1 = ").MaxTokens(budget(16)).DoWithContext(ctx)
	if err != nil {
		return "", err
	}
	output := formatChatResponse(response)
	if !strings.Contains(response.Content(), "2") {
		return output, fmt.Errorf("expected 2, got %q", response.Content())
	}
	return output, nil
}

func checkFIM(ctx context.Context, client *ds4.Client, model string) (string, error) {
	response, err := client.FIM().Model(model).Prompt("func add(a, b int) int {\n\treturn ").Suffix("\n}").MaxTokens(32).DoWithContext(ctx)
	if err != nil {
		return "", err
	}
	if response.Text() == "" {
		return formatFIMResponse(response), fmt.Errorf("received an empty FIM response")
	}
	return formatFIMResponse(response), nil
}

func formatChatResponse(response *ds4.ChatResponse) string {
	data, err := json.MarshalIndent(response, "", "  ")
	if err != nil {
		return fmt.Sprintf("response: %+v", response)
	}
	return string(data)
}

func formatFIMResponse(response *ds4.FIMResponse) string {
	data, err := json.MarshalIndent(response, "", "  ")
	if err != nil {
		return fmt.Sprintf("response: %+v", response)
	}
	return string(data)
}

func envOr(name, fallback string) string {
	if value := os.Getenv(name); value != "" {
		return value
	}
	return fallback
}

func fail(message string) {
	fmt.Fprintln(os.Stderr, "ds4check:", message)
	os.Exit(2)
}
