package ds4

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

// Protocol is the wire protocol used to talk to a provider.
type Protocol uint8

const (
	// ProtocolAuto probes the provider when models are discovered: Anthropic
	// Messages first, then OpenAI Responses, then Chat Completions. It is the
	// default.
	ProtocolAuto Protocol = iota
	// ProtocolAnthropic is the Anthropic Messages API.
	ProtocolAnthropic
	// ProtocolResponses is the OpenAI Responses API.
	ProtocolResponses
	// ProtocolChat is the OpenAI-style Chat Completions API.
	ProtocolChat
)

func (p Protocol) String() string {
	switch p {
	case ProtocolAnthropic:
		return "anthropic"
	case ProtocolResponses:
		return "responses"
	case ProtocolChat:
		return "chat"
	default:
		return "auto"
	}
}

// probeTimeout bounds each protocol probe request.
const probeTimeout = 20 * time.Second

// probeMessage is the prompt sent by protocol probes.
const probeMessage = "hi"

// protocolChoice is the outcome of probing one provider.
type protocolChoice struct {
	protocol Protocol
	path     string
	// probed records that the probe reached a verdict, so later forced
	// model refreshes do not spend tokens probing again.
	probed bool
	// model is the model that verified a native protocol. Other models on the
	// provider are verified lazily, because a gateway can serve each model
	// over a different protocol.
	model string
}

type modelKey struct {
	kind  backendKind
	model string
}

// resolveModelProtocol returns the backend for one model. The provider-level
// choice only counts for the model that verified it; any other model is probed
// once, on first use, and the verdict is cached.
func (c *Client) resolveModelProtocol(ctx context.Context, kind backendKind, model string) backend {
	b := c.backendFor(kind)
	if c.pins[kind] != ProtocolAuto {
		return b
	}
	c.modelsMu.Lock()
	detected := c.detected[kind]
	if !detected.probed || detected.protocol == ProtocolChat || detected.protocol == ProtocolAuto || detected.model == model {
		c.modelsMu.Unlock()
		return b
	}
	for {
		if choice, ok := c.modelChoices[modelKey{kind, model}]; ok {
			c.modelsMu.Unlock()
			b.protocol, b.path = choice.protocol, choice.path
			return b
		}
		wait, busy := c.modelProbing[modelKey{kind, model}]
		if !busy {
			break
		}
		c.modelsMu.Unlock()
		select {
		case <-wait:
		case <-ctx.Done():
			return b
		}
		c.modelsMu.Lock()
	}
	done := make(chan struct{})
	if c.modelProbing == nil {
		c.modelProbing = map[modelKey]chan struct{}{}
	}
	c.modelProbing[modelKey{kind, model}] = done
	c.modelsMu.Unlock()

	choice, err := c.probeModel(ctx, kind, model)

	c.modelsMu.Lock()
	delete(c.modelProbing, modelKey{kind, model})
	if err == nil && ctx.Err() == nil {
		if c.modelChoices == nil {
			c.modelChoices = map[modelKey]protocolChoice{}
		}
		c.modelChoices[modelKey{kind, model}] = choice
	}
	close(done)
	c.modelsMu.Unlock()
	if err == nil {
		b.protocol, b.path = choice.protocol, choice.path
	}
	return b
}

// probeModel verifies one model. Unlike probeProtocol, a rejection that names
// the model counts against that model's protocol and never against the
// provider, so the model falls through to the next protocol and finally to
// Chat Completions. Transport and server failures stay inconclusive.
func (c *Client) probeModel(ctx context.Context, kind backendKind, model string) (protocolChoice, error) {
	for _, proto := range []Protocol{ProtocolAnthropic, ProtocolResponses} {
		paths, valid := anthropicPaths, validAnthropicProbe
		if proto == ProtocolResponses {
			paths, valid = responsesPaths, validResponsesProbe
		}
		for _, path := range paths {
			if err := ctx.Err(); err != nil {
				return protocolChoice{}, err
			}
			body := any(map[string]any{"model": model, "max_tokens": 1,
				"messages": []map[string]any{{"role": "user", "content": probeMessage}}})
			if proto == ProtocolResponses {
				body = map[string]any{"model": model, "input": probeMessage, "max_output_tokens": 16, "store": false}
			}
			outcome, err := c.probeOnce(ctx, kind, proto, path, body, valid)
			if err != nil {
				return protocolChoice{}, err
			}
			if outcome == probeSupported {
				return protocolChoice{protocol: proto, path: path, probed: true, model: model}, nil
			}
		}
	}
	return protocolChoice{protocol: ProtocolChat, probed: true, model: model}, nil
}

// Candidate endpoint paths per protocol, in probe order.
var (
	anthropicPaths = []string{"/v1/messages", "/anthropic/v1/messages"}
	responsesPaths = []string{"/responses", "/v1/responses"}
)

// defaultPath returns the endpoint path used when a protocol is pinned.
// An empty path means the Chat Completions routing in ChatBuilder.endpoint.
func defaultPath(p Protocol) string {
	switch p {
	case ProtocolAnthropic:
		return anthropicPaths[0]
	case ProtocolResponses:
		return responsesPaths[0]
	default:
		return ""
	}
}

// WithOfficialProtocol pins the protocol for the official (WithBaseURL)
// provider instead of probing. With ProtocolAnthropic or ProtocolResponses the
// base URL must already include any path prefix the server needs.
func (c *Client) WithOfficialProtocol(p Protocol) *Client {
	c.pins[backendOfficial] = p
	return c
}

// WithLocalProtocol pins the protocol for the local (WithLocalURL) provider.
func (c *Client) WithLocalProtocol(p Protocol) *Client {
	c.pins[backendLocal] = p
	return c
}

// WithAnthropicProtocol pins the protocol for the WithAnthropicURL provider.
func (c *Client) WithAnthropicProtocol(p Protocol) *Client {
	c.pins[backendAnthropic] = p
	return c
}

// Protocols reports the protocol in use for each configured provider, keyed by
// "official", "local", and "anthropic". It triggers model discovery (and so
// protocol probing) if that has not run yet.
func (c *Client) Protocols() map[string]Protocol {
	c.refreshModels(context.Background(), false, false)
	out := map[string]Protocol{"official": c.backendFor(backendOfficial).protocol}
	if c.localURL != "" {
		out["local"] = c.backendFor(backendLocal).protocol
	}
	if c.anthropicURL != "" {
		out["anthropic"] = c.backendFor(backendAnthropic).protocol
	}
	return out
}

// legacyProtocol is what a provider speaks when probing is impossible.
func legacyProtocol(kind backendKind) Protocol {
	if kind == backendAnthropic {
		return ProtocolAnthropic
	}
	return ProtocolChat
}

// effectiveProtocol resolves a provider's protocol and endpoint path from its
// pin, its detected choice, or the legacy default, in that order.
func (c *Client) effectiveProtocol(kind backendKind, detected protocolChoice) (Protocol, string) {
	if pin := c.pins[kind]; pin != ProtocolAuto {
		return pin, defaultPath(pin)
	}
	if detected.protocol != ProtocolAuto {
		return detected.protocol, detected.path
	}
	legacy := legacyProtocol(kind)
	return legacy, defaultPath(legacy)
}

// probeProviders probes every provider that has models and no pinned protocol,
// concurrently. Results are keyed by backendKind; inconclusive probes retain
// the previous route while allowing a later refresh to retry. Probe failures
// never fail discovery.
func (c *Client) probeProviders(ctx context.Context, models [3][]string, reprobe bool) map[backendKind]protocolChoice {
	var (
		mu      sync.Mutex
		wg      sync.WaitGroup
		results = map[backendKind]protocolChoice{}
	)
	for _, kind := range []backendKind{backendOfficial, backendLocal, backendAnthropic} {
		if c.pins[kind] != ProtocolAuto || !c.providerConfigured(kind) {
			continue
		}
		if !reprobe && c.detected[kind].probed {
			continue
		}
		candidates := append([]string(nil), models[kind]...)
		if len(c.staticModels(kind)) == 0 {
			sort.Strings(candidates)
		}
		if len(candidates) == 0 {
			continue
		}
		wg.Add(1)
		go func(kind backendKind, candidates []string) {
			defer wg.Done()
			choice, err := c.probeProtocol(ctx, kind, candidates...)
			if err != nil {
				// Keep routing on the previous choice, but permit a later refresh
				// to retry even when this was an explicit Ping.
				choice = c.detected[kind]
				choice.probed = false
			}
			mu.Lock()
			results[kind] = choice
			mu.Unlock()
		}(kind, candidates)
	}
	wg.Wait()
	return results
}

func (c *Client) providerConfigured(kind backendKind) bool {
	switch kind {
	case backendLocal:
		return c.localURL != ""
	case backendAnthropic:
		return c.anthropicURL != ""
	default:
		return true
	}
}

func (c *Client) staticModels(kind backendKind) []string {
	if kind == backendAnthropic {
		return c.anthropicStatic
	}
	return nil
}

type probeOutcome uint8

const (
	probeInconclusive probeOutcome = iota
	probeSupported
	probeUnsupported
)

// probeProtocol records Chat only when every alternative endpoint is definitively
// absent. A model rejection is not evidence that its endpoint is unsupported.
func (c *Client) probeProtocol(ctx context.Context, kind backendKind, models ...string) (protocolChoice, error) {
	inconclusive := len(models) == 0
	for _, proto := range []Protocol{ProtocolAnthropic, ProtocolResponses} {
		paths, valid := anthropicPaths, validAnthropicProbe
		if proto == ProtocolResponses {
			paths, valid = responsesPaths, validResponsesProbe
		}
		for _, path := range paths {
			outcome := probeInconclusive
			modelAmbiguity := false
			seen := make(map[string]bool)
			for _, model := range models {
				if model == "" || seen[model] {
					continue
				}
				seen[model] = true
				body := map[string]any{"model": model, "max_tokens": 1,
					"messages": []map[string]any{{"role": "user", "content": probeMessage}}}
				if proto == ProtocolResponses {
					body = map[string]any{"model": model, "input": probeMessage, "max_output_tokens": 16, "store": false}
				}
				var err error
				outcome, err = c.probeOnce(ctx, kind, proto, path, body, valid)
				if outcome == probeSupported {
					return protocolChoice{protocol: proto, path: path, probed: true, model: model}, nil
				}
				if outcome == probeUnsupported || err != nil {
					break
				}
				modelAmbiguity = true
			}
			if outcome != probeUnsupported || modelAmbiguity {
				inconclusive = true
			}
		}
	}
	if inconclusive {
		return protocolChoice{}, errors.New("ds4: protocol probe: inconclusive")
	}
	return protocolChoice{protocol: ProtocolChat, probed: true}, nil
}

// probeOnce distinguishes absent endpoints from failures that can be retried.
// An inconclusive result without an error permits trying another model.
func (c *Client) probeOnce(ctx context.Context, kind backendKind, proto Protocol, path string, body any, valid func([]byte) bool) (probeOutcome, error) {
	data, err := json.Marshal(body)
	if err != nil {
		return probeInconclusive, err
	}
	ctx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()
	target := c.baseBackend(kind)
	target.protocol = proto
	resp, err := c.send(ctx, target, http.MethodPost, path, data, "application/json")
	if err != nil {
		return probeInconclusive, err
	}
	defer resp.Body.Close()
	respData, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return probeInconclusive, fmt.Errorf("ds4: protocol probe: read response: %w", err)
	}
	if resp.StatusCode == http.StatusOK && valid(respData) {
		return probeSupported, nil
	}
	// A missing model can use the same 404 as a missing route. Never turn
	// model-specific or ambiguous validation failures into negative cache entries.
	modelFailure := strings.Contains(strings.ToLower(string(respData)), "model")
	if modelFailure && (resp.StatusCode == http.StatusBadRequest || resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusUnprocessableEntity) {
		return probeInconclusive, nil
	}
	switch resp.StatusCode {
	case http.StatusNotFound, http.StatusMethodNotAllowed:
		return probeUnsupported, nil
	default:
		return probeInconclusive, errors.New("ds4: protocol probe: inconclusive response")
	}
}

func validAnthropicProbe(data []byte) bool {
	var resp struct {
		Type string `json:"type"`
	}
	return json.Unmarshal(data, &resp) == nil && resp.Type == "message"
}

func validResponsesProbe(data []byte) bool {
	var resp struct {
		Object string `json:"object"`
	}
	return json.Unmarshal(data, &resp) == nil && resp.Object == "response"
}
