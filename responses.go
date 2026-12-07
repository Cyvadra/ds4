package ds4

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"
)

type responsesRequest struct {
	Temperature     *float64        `json:"temperature,omitempty"`
	TopP            *float64        `json:"top_p,omitempty"`
	Model           string          `json:"model"`
	Instructions    string          `json:"instructions,omitempty"`
	Input           []any           `json:"input"`
	MaxOutputTokens int             `json:"max_output_tokens,omitempty"`
	Stream          bool            `json:"stream,omitempty"`
	Store           bool            `json:"store"`
	Background      bool            `json:"background,omitempty"`
	Reasoning       *responsesRea   `json:"reasoning,omitempty"`
	Text            *responsesText  `json:"text,omitempty"`
	Tools           []responsesTool `json:"tools,omitempty"`
	ToolChoice      any             `json:"tool_choice,omitempty"`
	User            string          `json:"user,omitempty"`
}

type responsesRea struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

type responsesText struct {
	Format struct {
		Type string `json:"type"`
	} `json:"format"`
}

type responsesTool struct {
	Type        string `json:"type"`
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters"`
	Strict      bool   `json:"strict"`
}

type responsesContent struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Detail   string `json:"detail,omitempty"`
}

type responsesMessageItem struct {
	Type    string             `json:"type"`
	Role    string             `json:"role"`
	Content []responsesContent `json:"content"`
}

type responsesCallItem struct {
	Type      string `json:"type"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type responsesOutputItem struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	// Output is a string, or []responsesContent for results with images.
	Output any `json:"output"`
}

func (item *responsesItem) UnmarshalJSON(data []byte) error {
	type plain responsesItem
	if err := json.Unmarshal(data, (*plain)(item)); err != nil {
		return err
	}
	item.raw = append(json.RawMessage(nil), data...)
	return nil
}

func responsesRawOutput(items []responsesItem) []json.RawMessage {
	if items == nil {
		return nil
	}
	output := make([]json.RawMessage, 0, len(items))
	for _, item := range items {
		raw := item.raw
		if raw == nil {
			raw, _ = json.Marshal(item)
		}
		output = append(output, raw)
	}
	return output
}

type responsesItem struct {
	raw     json.RawMessage
	Type    string `json:"type"`
	ID      string `json:"id"`
	CallID  string `json:"call_id"`
	Name    string `json:"name"`
	Args    string `json:"arguments"`
	Content []struct {
		Type    string `json:"type"`
		Text    string `json:"text"`
		Refusal string `json:"refusal"`
	} `json:"content"`
	Summary []struct {
		Text string `json:"text"`
	} `json:"summary"`
}

type responsesResponse struct {
	ID     string `json:"id"`
	Model  string `json:"model"`
	Status string `json:"status"`
	// Background reports whether the response outlives the connection. It is
	// a pointer so a provider that omits the field is distinguishable from one
	// that explicitly disables background mode.
	Background        *bool           `json:"background"`
	Output            []responsesItem `json:"output"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error *struct {
		Message string `json:"message"`
		Code    string `json:"code"`
	} `json:"error"`
	Usage *responsesUsage `json:"usage"`
}

type responsesUsage struct {
	InputTokens        int `json:"input_tokens"`
	OutputTokens       int `json:"output_tokens"`
	TotalTokens        int `json:"total_tokens"`
	InputTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"input_tokens_details"`
}

func (u *responsesUsage) toUsage() Usage {
	if u == nil {
		return Usage{}
	}
	total := u.TotalTokens
	if total == 0 {
		total = u.InputTokens + u.OutputTokens
	}
	return Usage{
		PromptTokens:          u.InputTokens,
		CompletionTokens:      u.OutputTokens,
		TotalTokens:           total,
		PromptCacheHitTokens:  u.InputTokensDetails.CachedTokens,
		PromptCacheMissTokens: u.InputTokens - u.InputTokensDetails.CachedTokens,
	}
}

// toResponsesRequest translates a built ChatRequest into a Responses API body.
func toResponsesRequest(req *ChatRequest) (*responsesRequest, error) {
	switch {
	case req.Thinking != nil && req.Thinking.Type == "disabled":
		return nil, fmt.Errorf("ds4: chat: Thinking(false) is not supported on the responses protocol")
	case req.LogProbs:
		return nil, fmt.Errorf("ds4: chat: LogProbs is not supported on the responses protocol")
	case len(req.Stop) > 0:
		return nil, fmt.Errorf("ds4: chat: Stop is not supported on the responses protocol")
	}
	out := &responsesRequest{
		Temperature:     req.Temperature,
		TopP:            req.TopP,
		Model:           req.Model,
		MaxOutputTokens: req.MaxTokens,
		User:            req.UserID,
		Input:           []any{},
	}
	if req.ResponseFormat != nil && req.ResponseFormat.Type == "json_object" {
		out.Text = &responsesText{}
		out.Text.Format.Type = "json_object"
	}
	if req.Thinking != nil && req.Thinking.Type == "enabled" || req.ReasoningEffort != "" {
		out.Reasoning = &responsesRea{Summary: "auto", Effort: responsesEffort(req.ReasoningEffort)}
	}
	for _, tool := range req.Tools {
		schema := tool.Function.Parameters
		if schema == nil {
			schema = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		out.Tools = append(out.Tools, responsesTool{
			Type:        "function",
			Name:        tool.Function.Name,
			Description: tool.Function.Description,
			Parameters:  schema,
			Strict:      tool.Function.Strict,
		})
	}
	if req.ToolChoice != nil {
		choice, err := responsesToolChoiceFrom(req.ToolChoice)
		if err != nil {
			return nil, err
		}
		out.ToolChoice = choice
	}

	var instructions []string
	for _, message := range req.Messages {
		if message.Prefix {
			return nil, fmt.Errorf("ds4: chat: prefix completion is not supported on the responses protocol")
		}
		switch message.Role {
		case RoleSystem:
			instructions = append(instructions, message.Content)
		case RoleUser:
			var content []responsesContent
			for _, image := range message.imageInputs {
				content = append(content, responsesImage(image))
			}
			if message.Content != "" {
				content = append(content, responsesContent{Type: "input_text", Text: message.Content})
			}
			if len(content) > 0 {
				out.Input = append(out.Input, responsesMessageItem{Type: "message", Role: RoleUser, Content: content})
			}
		case RoleAssistant:
			if message.responsesOutput != nil {
				for _, item := range message.responsesOutput {
					out.Input = append(out.Input, item)
				}
				continue
			}
			if message.Content != "" {
				out.Input = append(out.Input, responsesMessageItem{
					Type: "message", Role: RoleAssistant,
					Content: []responsesContent{{Type: "output_text", Text: message.Content}},
				})
			}
			for _, call := range message.ToolCalls {
				arguments := call.Function.Arguments
				if strings.TrimSpace(arguments) == "" {
					arguments = "{}"
				}
				out.Input = append(out.Input, responsesCallItem{Type: "function_call", CallID: call.ID, Name: call.Function.Name, Arguments: arguments})
			}
		case RoleTool:
			var output any = message.Content
			if len(message.imageInputs) > 0 {
				var parts []responsesContent
				if message.Content != "" {
					parts = append(parts, responsesContent{Type: "input_text", Text: message.Content})
				}
				for _, image := range message.imageInputs {
					parts = append(parts, responsesImage(image))
				}
				output = parts
			}
			out.Input = append(out.Input, responsesOutputItem{Type: "function_call_output", CallID: message.ToolCallID, Output: output})
		default:
			return nil, fmt.Errorf("ds4: chat: role %q is not supported on the responses protocol", message.Role)
		}
	}
	out.Instructions = strings.Join(instructions, "\n\n")
	return out, nil
}

// responsesImage converts an image input, mapping the ImageDetailOriginal
// level, which OpenAI lacks, onto "high".
func responsesImage(image imageInput) responsesContent {
	detail := image.Detail
	if detail == ImageDetailOriginal {
		detail = ImageDetailHigh
	}
	return responsesContent{Type: "input_image", ImageURL: image.URL, Detail: detail}
}

// responsesEffort maps ds4 effort names onto the Responses API's values.
func responsesEffort(effort string) string {
	switch effort {
	case EffortMax:
		return "xhigh"
	default:
		return effort
	}
}

func responsesToolChoiceFrom(choice any) (any, error) {
	switch value := choice.(type) {
	case string:
		switch value {
		case "auto", "none", "required":
			return value, nil
		}
	case map[string]any:
		if function, ok := value["function"].(map[string]any); ok {
			if name, ok := function["name"].(string); ok && name != "" {
				return map[string]any{"type": "function", "name": name}, nil
			}
		}
	}
	return nil, fmt.Errorf("ds4: chat: unsupported ToolChoice %v for the responses protocol", choice)
}

func responsesFinishReason(resp *responsesResponse, toolCalls int) string {
	switch {
	case resp.Status == "incomplete" && resp.IncompleteDetails != nil && resp.IncompleteDetails.Reason == "content_filter":
		return FinishReasonContentFilter
	case resp.Status == "incomplete":
		return FinishReasonLength
	case toolCalls > 0:
		return FinishReasonToolCalls
	default:
		return FinishReasonStop
	}
}

// fromResponsesResponse converts a Responses API response into a ChatResponse.
func fromResponsesResponse(resp *responsesResponse) *ChatResponse {
	message := Message{Role: RoleAssistant, responsesOutput: responsesRawOutput(resp.Output)}
	var content, reasoning strings.Builder
	for _, item := range resp.Output {
		switch item.Type {
		case "message":
			for _, part := range item.Content {
				content.WriteString(part.Text)
				content.WriteString(part.Refusal)
			}
		case "reasoning":
			// OpenAI returns a reasoning summary; some providers instead
			// return the raw text as reasoning_text content with no summary.
			var texts []string
			for _, part := range item.Summary {
				texts = append(texts, part.Text)
			}
			if len(texts) == 0 {
				for _, part := range item.Content {
					if part.Type == "reasoning_text" {
						texts = append(texts, part.Text)
					}
				}
			}
			for _, text := range texts {
				if reasoning.Len() > 0 {
					reasoning.WriteString("\n\n")
				}
				reasoning.WriteString(text)
			}
		case "function_call":
			arguments := item.Args
			if arguments == "" {
				arguments = "{}"
			}
			id := item.CallID
			if id == "" {
				id = item.ID
			}
			message.ToolCalls = append(message.ToolCalls, ToolCall{ID: id, Type: "function", Function: FunctionCall{Name: item.Name, Arguments: arguments}})
		}
	}
	message.Content = content.String()
	message.ReasoningContent = reasoning.String()
	return &ChatResponse{
		ID:      resp.ID,
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   resp.Model,
		Choices: []Choice{{Message: message, FinishReason: responsesFinishReason(resp, len(message.ToolCalls))}},
		Usage:   resp.Usage.toUsage(),
	}
}

func (b *ChatBuilder) doResponses(ctx context.Context, target backend, req *ChatRequest) (*ChatResponse, error) {
	body, err := toResponsesRequest(req)
	if err != nil {
		return nil, err
	}
	data, err := b.client.doRequest(ctx, target, "POST", target.path, body)
	if err != nil {
		return nil, err
	}
	var resp responsesResponse
	if err := json.Unmarshal(data, &resp); err != nil {
		return nil, fmt.Errorf("ds4: unmarshal response: %w", err)
	}
	if resp.Error != nil && resp.Error.Message != "" {
		return nil, &APIError{Message: resp.Error.Message, Type: resp.Error.Code}
	}
	return fromResponsesResponse(&resp), nil
}

// responsesStreamEvent covers the Responses streaming event payloads ds4 reads.
type responsesStreamEvent struct {
	Type string `json:"type"`
	// SequenceNumber orders events within one response. It is the cursor used
	// to resume a background stream with starting_after.
	SequenceNumber int64             `json:"sequence_number"`
	OutputIndex    int               `json:"output_index"`
	Delta          string            `json:"delta"`
	Item           responsesItem     `json:"item"`
	Response       responsesResponse `json:"response"`
	Message        string            `json:"message"`
	Code           string            `json:"code"`
}

// streamResponses consumes a Responses SSE stream. When the request opted into
// resumable streaming, a transport interruption reconnects to the same
// background response from the last received sequence_number, up to the
// configured attempt limit.
func (b *ChatBuilder) streamResponses(ctx context.Context, target backend, req *ChatRequest, handler func(ChatStreamChunk) error) error {
	body, err := toResponsesRequest(req)
	if err != nil {
		return err
	}
	body.Stream = true
	resumeAttempts := b.resumeAttempts
	if resumeAttempts > 0 {
		// Only a stored background response stays addressable after the
		// connection is lost, which is what makes starting_after possible.
		body.Background = true
		body.Store = true
	}

	state := streamDelivery{ctx: ctx}
	var (
		id, model string
		created   = time.Now().Unix()
		toolIdx   = map[int]int{} // output_index -> tool call index
		doneItems = map[int]responsesItem{}
		varOutput []json.RawMessage
		finished  bool
		failed    bool
		lastSeq   int64
		canResume = resumeAttempts > 0
	)
	emit := func(delta Delta, finish *string, usage *Usage) error {
		return state.call(func() error {
			return handler(ChatStreamChunk{
				ID:              id,
				Object:          "chat.completion.chunk",
				Created:         created,
				Model:           model,
				Choices:         []StreamChoice{{Delta: delta, FinishReason: finish}},
				Usage:           usage,
				responsesOutput: varOutput,
			})
		})
	}

	// consume reads one connection. Accumulators live outside so a resumed
	// stream continues where the interrupted one stopped.
	consume := func(stream io.ReadCloser) error {
		defer stream.Close()
		_, readErr := parseSSE(stream, func(data []byte) error {
			var event responsesStreamEvent
			if err := json.Unmarshal(data, &event); err != nil {
				state.parseErr = fmt.Errorf("ds4: unmarshal stream event: %w", err)
				return state.parseErr
			}
			if event.SequenceNumber > 0 {
				// starting_after normally prevents replays, but the cursor also
				// protects callers from a provider that ignores it.
				if event.SequenceNumber <= lastSeq {
					return nil
				}
				lastSeq = event.SequenceNumber
			}
			switch event.Type {
			case "response.created":
				id, model = event.Response.ID, event.Response.Model
				state.id = id
				if event.Response.Background != nil {
					canResume = *event.Response.Background
				}
				return emit(Delta{Role: RoleAssistant}, nil, nil)

			case "response.output_item.added":
				if event.Item.Type != "function_call" {
					return nil
				}
				index := len(toolIdx)
				toolIdx[event.OutputIndex] = index
				callID := event.Item.CallID
				if callID == "" {
					callID = event.Item.ID
				}
				return emit(Delta{ToolCalls: []StreamToolCall{{
					Index: index, ID: callID, Type: "function",
					Function: FunctionCall{Name: event.Item.Name},
				}}}, nil, nil)

			case "response.output_text.delta":
				return emit(Delta{Content: event.Delta}, nil, nil)

			case "response.refusal.delta":
				return emit(Delta{Content: event.Delta}, nil, nil)

			case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
				return emit(Delta{ReasoningContent: event.Delta}, nil, nil)

			case "response.function_call_arguments.delta":
				index, ok := toolIdx[event.OutputIndex]
				if !ok {
					return nil
				}
				return emit(Delta{ToolCalls: []StreamToolCall{{
					Index: index, Function: FunctionCall{Arguments: event.Delta},
				}}}, nil, nil)

			case "response.output_item.done":
				doneItems[event.OutputIndex] = event.Item
				return nil

			case "response.completed", "response.incomplete":
				finished = true
				output := event.Response.Output
				if len(output) == 0 && len(doneItems) > 0 {
					indices := make([]int, 0, len(doneItems))
					for index := range doneItems {
						indices = append(indices, index)
					}
					sort.Ints(indices)
					for _, index := range indices {
						output = append(output, doneItems[index])
					}
				}
				varOutput = responsesRawOutput(output)
				finish := responsesFinishReason(&event.Response, len(toolIdx))
				var usage *Usage
				if b.includeUsage {
					converted := event.Response.Usage.toUsage()
					usage = &converted
				}
				if err := emit(Delta{}, &finish, usage); err != nil {
					return err
				}
				return errSSETerminal

			case "response.failed":
				failed = true
				if e := event.Response.Error; e != nil {
					state.parseErr = &APIError{Message: e.Message, Type: e.Code}
					return state.parseErr
				}
				state.parseErr = &APIError{Message: "response failed"}
				return state.parseErr

			case "error":
				state.parseErr = &APIError{Message: event.Message, Type: event.Code}
				return state.parseErr
			}
			return nil
		})
		return state.result(ctx, ProtocolResponses, finished, readErr)
	}

	stream, err := b.client.doStreamRequest(ctx, target, http.MethodPost, target.path, body)
	if err != nil {
		return err
	}
	// reconnect consumes stream and, after a transport interruption, resumes
	// the same background response from the last sequence number.
	reconnect := func(stream io.ReadCloser) error {
		for attempt := 0; ; attempt++ {
			err := consume(stream)
			var interrupted *StreamInterruptedError
			if err == nil || resumeAttempts <= 0 || !errors.As(err, &interrupted) {
				return err
			}
			if !canResume || id == "" || lastSeq == 0 {
				// Nothing to reconnect to: the provider did not store the
				// response, or it never gave us a cursor.
				return err
			}
			if attempt >= resumeAttempts {
				return withResumeAttempts(interrupted, attempt)
			}
			if attempt > 0 {
				if err := waitBackoff(ctx, attempt-1, 0); err != nil {
					return err
				}
			}
			stream, err = b.resumeResponses(ctx, target, id, lastSeq)
			if err != nil {
				// A caller cancellation during reconnect is not an interruption.
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}
				return withResumeFailure(interrupted, attempt+1, err)
			}
		}
	}
	err = reconnect(stream)
	// A background response outlives the connection, so one the caller or the
	// library abandoned would keep generating (and billing) on the server.
	if err != nil && resumeAttempts > 0 && canResume && id != "" && !finished && !failed {
		b.cancelResponse(ctx, target, id)
	}
	return err
}

// resumeResponses re-opens a stored background response after sequence after.
// The provider replays the events that follow the cursor.
func (b *ChatBuilder) resumeResponses(ctx context.Context, target backend, id string, after int64) (io.ReadCloser, error) {
	path := strings.TrimRight(target.path, "/") + "/" + url.PathEscape(id) +
		"?stream=true&starting_after=" + strconv.FormatInt(after, 10)
	return b.client.doStreamRequest(ctx, target, http.MethodGet, path, nil)
}

// cancelResponseTimeout bounds the best-effort cancel request sent when a
// resumable stream is abandoned, so a cancelled caller is not held up long.
const cancelResponseTimeout = 5 * time.Second

// cancelResponse asks the provider to stop a background response. It runs even
// after the caller's context is cancelled and ignores failures: the provider
// may not support cancellation, or the response may already be finished.
func (b *ChatBuilder) cancelResponse(ctx context.Context, target backend, id string) {
	cancelCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), cancelResponseTimeout)
	defer cancel()
	path := strings.TrimRight(target.path, "/") + "/" + url.PathEscape(id) + "/cancel"
	resp, err := b.client.send(cancelCtx, target, http.MethodPost, path, nil, "application/json")
	if err != nil {
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64*1024))
	resp.Body.Close()
}

// withResumeAttempts reports how many reconnects were tried before giving up.
func withResumeAttempts(interrupted *StreamInterruptedError, attempts int) error {
	decorated := *interrupted
	decorated.ResumeAttempts = attempts
	return &decorated
}

// withResumeFailure keeps the interruption contract while recording why the
// last reconnect attempt could not be opened.
func withResumeFailure(interrupted *StreamInterruptedError, attempts int, resumeErr error) error {
	decorated := *interrupted
	decorated.ResumeAttempts = attempts
	decorated.ResumeError = resumeErr
	return &decorated
}
