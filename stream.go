package ds4

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
)

// ChatStreamChunk is a single incremental piece of a streaming chat completion.
type ChatStreamChunk struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Created int64          `json:"created"`
	Model   string         `json:"model"`
	Choices []StreamChoice `json:"choices"`
	// Usage is only populated in the final chunk when stream_options.include_usage is true.
	Usage *Usage `json:"usage"`

	// anthropicContent carries the complete assistant content on the final
	// chunk of an Anthropic stream, for ChatStreamAccumulator.
	anthropicContent json.RawMessage
	responsesOutput  []json.RawMessage
}

// StreamChoice is one alternative within a streaming chunk.
type StreamChoice struct {
	Index        int     `json:"index"`
	Delta        Delta   `json:"delta"`
	FinishReason *string `json:"finish_reason"`
}

// Delta holds the incremental content fields for a streaming chunk.
type Delta struct {
	Role             string           `json:"role"`
	Content          string           `json:"content"`
	ReasoningContent string           `json:"reasoning_content,omitempty"`
	ToolCalls        []StreamToolCall `json:"tool_calls,omitempty"`
}

// UnmarshalJSON accepts reasoning fields used by OpenAI-compatible providers.
// reasoning_content remains canonical in the public API.
func (d *Delta) UnmarshalJSON(data []byte) error {
	type deltaAlias Delta
	var wire struct {
		deltaAlias
		Reasoning        string            `json:"reasoning"`
		ReasoningDetails []reasoningDetail `json:"reasoning_details"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	*d = Delta(wire.deltaAlias)
	if d.ReasoningContent != "" {
		return nil
	}
	if wire.Reasoning != "" {
		d.ReasoningContent = wire.Reasoning
		return nil
	}
	for _, detail := range wire.ReasoningDetails {
		d.ReasoningContent += detail.Text
	}
	return nil
}

type reasoningDetail struct {
	Text string `json:"text"`
}

// StreamToolCall is an incremental tool call. Index identifies the call when
// multiple tool calls are interleaved across streaming chunks.
type StreamToolCall struct {
	Index    int          `json:"index"`
	ID       string       `json:"id,omitempty"`
	Type     string       `json:"type,omitempty"`
	Function FunctionCall `json:"function"`
}

// FIMStreamChunk is a single incremental piece of a streaming FIM completion.
type FIMStreamChunk struct {
	ID      string            `json:"id"`
	Object  string            `json:"object"`
	Created int64             `json:"created"`
	Model   string            `json:"model"`
	Choices []FIMStreamChoice `json:"choices"`
}

// FIMStreamChoice is one alternative within a FIM streaming chunk.
type FIMStreamChoice struct {
	Index        int     `json:"index"`
	Text         string  `json:"text"`
	FinishReason *string `json:"finish_reason"`
}

// StreamInterruptedError reports a transport interruption after a streaming
// response was opened. Partial output remains owned by the caller. It is not a
// resumable checkpoint, and the library only reconnects when the request opted
// into resumable streaming on the Responses protocol.
type StreamInterruptedError struct {
	Protocol   Protocol
	ResponseID string
	// ChunksDelivered is true if at least one callback returned successfully.
	// A failing callback may also have performed side effects.
	ChunksDelivered bool
	// ResumeAttempts counts reconnects to the same server response that were
	// attempted before the stream was abandoned. It is zero when resumable
	// streaming was not requested, or the provider made it impossible.
	ResumeAttempts int
	// ResumeError is the diagnostic error from the last reconnect attempt,
	// when opening it failed. It is not part of the unwrap chain.
	ResumeError error
	Err         error
}

func (e *StreamInterruptedError) Error() string {
	return fmt.Sprintf("ds4: %s stream interrupted: %v", e.Protocol, e.Err)
}

func (e *StreamInterruptedError) Unwrap() error { return e.Err }

// streamDelivery tracks callback origin independently of the error's type.
type streamDelivery struct {
	// ctx, when set, stops further callbacks once the caller cancels.
	ctx         context.Context
	delivered   bool
	callbackErr error
	// parseErr identifies protocol/decoding failures, which are not transport interruptions.
	parseErr error
	id       string
}

func (s *streamDelivery) call(fn func() error) error {
	if s.ctx != nil && s.ctx.Err() != nil {
		return s.ctx.Err()
	}
	if err := fn(); err != nil {
		s.callbackErr = err
		return err
	}
	s.delivered = true
	return nil
}

func (s *streamDelivery) result(ctx context.Context, protocol Protocol, complete bool, err error) error {
	if s.callbackErr != nil {
		return s.callbackErr
	}
	if err != nil {
		if s.parseErr != nil {
			return err
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return err
		}
	} else if complete {
		return nil
	} else {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		err = io.ErrUnexpectedEOF
	}
	return &StreamInterruptedError{Protocol: protocol, ResponseID: s.id, ChunksDelivered: s.delivered, Err: err}
}

// choiceCompletion supports compatible providers that omit [DONE] but finish
// every observed choice before clean EOF. Usage-only chunks add no choices.
type choiceCompletion map[int]bool

func (c choiceCompletion) observe(index int, finish *string) {
	if _, ok := c[index]; !ok {
		c[index] = false
	}
	if finish != nil && *finish != "" {
		c[index] = true
	}
}
func (c choiceCompletion) complete() bool {
	if len(c) == 0 {
		return false
	}
	for _, done := range c {
		if !done {
			return false
		}
	}
	return true
}

// errSSETerminal is internal; callback errors with this value are still retained
// by streamDelivery and must not be mistaken for successful completion.
var errSSETerminal = errors.New("ds4: internal SSE terminal")

const maxSSEEventSize = 4 * 1024 * 1024

// splitSSELine recognizes all SSE line endings, including a CRLF split across
// reads. An unterminated final line is returned, but never dispatches an event.
func splitSSELine(data []byte, atEOF bool) (advance int, token []byte, err error) {
	for i, b := range data {
		switch b {
		case '\n':
			return i + 1, data[:i], nil
		case '\r':
			if i+1 == len(data) && !atEOF {
				return 0, nil, nil
			}
			n := i + 1
			if n < len(data) && data[n] == '\n' {
				n++
			}
			return n, data[:i], nil
		}
	}
	if atEOF && len(data) > 0 {
		return len(data), data, nil
	}
	return 0, nil, nil
}

// parseSSE dispatches data only at blank lines and reports whether [DONE] was
// observed. Pending data is discarded at EOF or reader failure. Native adapters
// stop with errSSETerminal after their protocol-specific terminal event.
func parseSSE(r io.Reader, handler func([]byte) error) (bool, error) {
	scanner := bufio.NewScanner(r)
	// Allow the data prefix, initial BOM and line ending beyond the payload cap;
	// bound non-data lines as well so comments cannot grow memory indefinitely.
	scanner.Buffer(make([]byte, 64*1024), maxSSEEventSize+16)
	scanner.Split(splitSSELine)
	var payload []byte
	hasData, firstLine := false, true
	for scanner.Scan() {
		line := scanner.Text()
		if firstLine {
			line = strings.TrimPrefix(line, "\uFEFF")
			firstLine = false
		}
		if line == "" {
			if !hasData {
				continue
			}
			if string(payload) == "[DONE]" {
				return true, nil
			}
			if err := handler(payload); err != nil {
				if err == errSSETerminal {
					return false, nil
				}
				return false, err
			}
			// Handlers may retain the supplied bytes.
			payload, hasData = nil, false
			continue
		}
		field, value, _ := strings.Cut(line, ":")
		if field != "data" {
			continue
		}
		value = strings.TrimPrefix(value, " ")
		size := len(payload) + len(value)
		if hasData {
			size++
		}
		if size > maxSSEEventSize {
			return false, fmt.Errorf("ds4: SSE event exceeds %d bytes", maxSSEEventSize)
		}
		if hasData {
			payload = append(payload, '\n')
		}
		payload = append(payload, value...)
		hasData = true
	}
	return false, scanner.Err()
}

// ChatStreamAccumulator rebuilds the assistant message of a streamed chat
// completion, joining content, reasoning, and tool-call deltas. Feed it every
// chunk, then append Message() to the conversation so a following tool-result
// turn carries the full assistant message, including Anthropic thinking
// signatures.
//
//	var acc ds4.ChatStreamAccumulator
//	err := builder.Stream(func(chunk ds4.ChatStreamChunk) error {
//	    acc.Add(chunk)
//	    return nil
//	})
//	if err != nil {
//	    return err // acc retains partial output; do not execute partial tools.
//	}
//	builder.AddMessage(acc.Message())
type ChatStreamAccumulator struct {
	content          strings.Builder
	reasoning        strings.Builder
	toolCalls        []ToolCall
	finishReason     string
	usage            *Usage
	anthropicContent json.RawMessage
	responsesOutput  []json.RawMessage
}

// Add folds chunk into the accumulated message. Only the first choice is used.
func (a *ChatStreamAccumulator) Add(chunk ChatStreamChunk) {
	if chunk.Usage != nil {
		a.usage = chunk.Usage
	}
	if chunk.responsesOutput != nil {
		a.responsesOutput = chunk.responsesOutput
	}
	if len(chunk.anthropicContent) > 0 {
		a.anthropicContent = chunk.anthropicContent
	}
	for _, choice := range chunk.Choices {
		if choice.Index != 0 {
			continue
		}
		a.content.WriteString(choice.Delta.Content)
		a.reasoning.WriteString(choice.Delta.ReasoningContent)
		for _, call := range choice.Delta.ToolCalls {
			for len(a.toolCalls) <= call.Index {
				a.toolCalls = append(a.toolCalls, ToolCall{Type: "function"})
			}
			target := &a.toolCalls[call.Index]
			if call.ID != "" {
				target.ID = call.ID
			}
			if call.Type != "" {
				target.Type = call.Type
			}
			target.Function.Name += call.Function.Name
			target.Function.Arguments += call.Function.Arguments
		}
		if choice.FinishReason != nil {
			a.finishReason = *choice.FinishReason
		}
	}
}

// Message returns the accumulated assistant message.
func (a *ChatStreamAccumulator) Message() Message {
	return Message{
		Role:             RoleAssistant,
		Content:          a.content.String(),
		ReasoningContent: a.reasoning.String(),
		ToolCalls:        append([]ToolCall(nil), a.toolCalls...),
		anthropicContent: a.anthropicContent,
		responsesOutput:  a.responsesOutput,
	}
}

// FinishReason returns the last finish reason seen in the stream. It does not
// prove transport completion: always check the streaming method's returned error.
func (a *ChatStreamAccumulator) FinishReason() string { return a.finishReason }

// Usage returns the token usage reported by the stream, or nil.
func (a *ChatStreamAccumulator) Usage() *Usage { return a.usage }
