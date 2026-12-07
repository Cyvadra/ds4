# DeepSeek V4 API behavior

Snapshot date: **2026-08-03**.

## Transport and authentication

- Base URL: `https://api.deepseek.com`
- Chat endpoint: `POST /chat/completions`
- Model discovery: `GET /models`
- Authentication: `Authorization: Bearer <DEEPSEEK_API_KEY>`
- Request media type: `application/json`
- Streaming transport: server-sent events (SSE), terminated by
  `data: [DONE]`

## Model discovery and routing

`Client` may be configured with both the official API and a local
OpenAI-compatible endpoint using `WithLocalKey` and `WithLocalURL`. Before the
first completion request, the client loads `/models` from each configured
backend. It loads official models first and local models second, so a duplicate
model ID routes to the local endpoint.

Every provider's wire protocol is probed when models are discovered: Anthropic
Messages, then OpenAI Responses, then Chat Completions (see the README's
"Protocol detection"). An optional Anthropic Messages backend (`WithAnthropicURL`) is discovered
through `GET /v1/models` with `x-api-key` and `anthropic-version` headers, or
registered statically with `WithAnthropicModels`. Keys not scoped to a
workspace also need `WithAnthropicWorkspace`, which sends
`anthropic-workspace-id`. Dated IDs such as `claude-haiku-4-5-20251001` are
also registered under their undated alias. Precedence for duplicate IDs
is local, then Anthropic, then official. Its completions use
`POST /v1/messages`.

The routing map is retained in memory for the client lifetime. `Ping()` forces
a refresh and reports discovery errors; without `Ping`, later requests do not
repeat model discovery. A failure from one backend does not remove models
successfully loaded from the other. A model absent from the resulting map is
rejected before a completion request is sent.

Each `/models` and completion request uses the key belonging to its selected
backend. An empty local key omits the `Authorization` header. FIM completion
endpoints retain Bearer authentication even when chat detection selects Messages.
Inconclusive protocol probes preserve the previous selection and remain retryable;
only definitive unsupported-endpoint results are cached as negative capabilities.
Protocols are verified per model: the first request for each model on an unpinned
provider probes it once, and explicit `Temperature` or `TopP` on an auto-detected
Messages route use Chat Completions, which can carry them.

Responses tool continuations should retain the original in-memory assistant
message via `AppendResponse` or `ChatStreamAccumulator.Message()` so ordered opaque
reasoning items survive replay. Explicit `Thinking(false)` uses automatic Chat
fallback, or returns an unsupported-option error if Responses is pinned.

Minimal request:

```json
{
  "model": "deepseek-flash",
  "messages": [
    {"role": "user", "content": "Hello"}
  ]
}
```

The documented V4 model values are `deepseek-flash`, `deepseek-v4-pro`, and
`deepseek-flash`. Important optional Chat fields include `thinking`,
`reasoning_effort`, `max_tokens`, `response_format`, `stop`, `stream`,
`stream_options`, `temperature`, `top_p`, `tools`, `tool_choice`, `logprobs`,
and `top_logprobs`.

## Image understanding

The vision model is `deepseek-flash`. Its Chat Completions image
input is an OpenAI-compatible `content` block array on a `user` message:

```json
{
  "role": "user",
  "content": [
    {"type": "text", "text": "What is in this image?"},
    {"type": "image_url", "image_url": {
      "url": "https://example.com/image.png",
      "detail": "original"
    }}
  ]
}
```

`ChatBuilder.WithImageURL(url, detail...)` emits an `image_url` block for an
absolute HTTP(S) URL. `ChatBuilder.WithImageBase64(data, mediaType, detail...)`
encodes raw JPEG, PNG, GIF, or WebP bytes into a Base64 data URL and emits the
same block. Calls may be mixed and repeated; at build time ds4 attaches all
images to the final user message, irrespective of fluent-call order, and sets
the request model to `deepseek-flash`.

The optional detail value is `low`, `high`, `original`, or `auto`. `low`
downscales to 512x512 before inference; the other values preserve the original
image, with `auto` currently behaving like `original`.

Images are valid only in `user` messages. The supported formats are JPEG, PNG,
GIF, and WebP. DeepSeek limits inline and URL images to 32 MiB each, permits
600 images per request, limits the overall request body to 48 MiB, and permits
an 8192-character URL with a 60-second download time. A maximum dimension is
8192 pixels per side, reduced to 4096 when a request has 15 or more images.
Use the Files API outside this package for the 64 MiB uploaded-file path.

## Thinking responses

Enable or disable thinking with:

```json
{
  "thinking": {"type": "enabled"},
  "reasoning_effort": "high"
}
```

Thinking is enabled by default and the default effort is `high`. A non-streamed
assistant message returns reasoning in `reasoning_content` and the final answer
in `content`; streamed responses expose corresponding deltas.

For an ordinary multi-round conversation without tool calls, old
`reasoning_content` is optional and is ignored if sent. For a tool-calling
reasoning sequence, preserve the complete assistant message, including
`reasoning_content` and `tool_calls`, in every subsequent request. Omitting it
can produce HTTP 400.

## Tool calls

Tools use OpenAI-compatible function definitions. The model proposes calls but
does not execute application functions. The caller must:

1. Send the available tools with the conversation.
2. Append the full assistant message containing `tool_calls`.
3. Execute each selected function in the application.
4. Append a `tool` message with the matching `tool_call_id` and result.
5. Request the model's next response.

Strict function schemas are beta. Use the beta route and set `strict: true` on
every function. The server validates schemas. Supported schema types include
`object`, `string`, `number`, `integer`, `boolean`, `array`, `enum`, and
`anyOf`. Every object property must be required and `additionalProperties`
must be `false`.

## JSON output

Set `response_format` to `{"type":"json_object"}`. The prompt must contain
the word `json`; DeepSeek also recommends including an example of the desired
shape and allowing enough `max_tokens` to avoid truncation. The official guide
warns that JSON mode can occasionally return empty content, in which case the
prompt should be adjusted and the request retried as appropriate.

JSON mode guarantees syntactically valid JSON, not conformance to an arbitrary
application schema. Use strict tool calls when server-enforced function
arguments are required.

## Beta completions

Beta features use `https://api.deepseek.com/beta` as their base URL, equivalent
to prefixing normal paths with `/beta` when the client base remains
`https://api.deepseek.com`.

### Chat prefix completion

Use the normal Chat Completions schema. The final message must have role
`assistant` and `prefix: true`; its `content` is the text the model continues.

### Fill-in-the-middle

FIM accepts a required `prompt` and an optional `suffix`, filling content
between them. It is beta, supports a maximum of 4K generated tokens, and is
listed as non-thinking only for both V4 models.

## Parameter notes

- `temperature` ranges from 0 to 2 and defaults to 1.
- `top_p` ranges up to 1 and defaults to 1.
- DeepSeek recommends changing either `temperature` or `top_p`, not both.
- `top_logprobs` ranges from 0 to 20 and requires `logprobs: true`.
- `frequency_penalty` and `presence_penalty` are deprecated and have no effect.
- `user_id` permits ASCII letters, digits, `-`, and `_`, up to 512 characters;
  it must not contain private user information.

## HTTP errors

| Status | Meaning | Typical action |
| ---: | --- | --- |
| 400 | Invalid request format | Correct the body using the returned message |
| 401 | Authentication failed | Check the API key |
| 402 | Insufficient balance | Check or fund the account |
| 422 | Invalid parameters | Correct fields using the returned message |
| 429 | Rate limit reached | Pace or back off requests |
| 500 | Server error | Retry after a short delay |
| 503 | Service overloaded | Retry after a short delay |

Retries should use bounded exponential backoff with jitter and should not be
applied blindly to invalid requests or authentication failures.

## Client stream reliability

The Go client's streaming methods retain partial output in caller-owned buffers
(such as `ChatStreamAccumulator`) and do not automatically regenerate or resume
an opened response, except when a Responses stream opts into `ResumeStream`.
Check the returned error before accepting an assistant message, replaying native
provider state, or executing tools. A finish reason in an accumulated chunk
alone is not proof of successful transport completion.

Completion rules are protocol-specific:

- Chat/FIM accept `[DONE]`, or clean EOF after at least one observed choice and
  nonempty finish reasons for every observed choice. Usage trailers are delivered.
- Anthropic requires `message_stop`; the final finish/usage/native-content chunk
  is emitted only then.
- Responses requires `response.completed` or `response.incomplete`; incomplete
  is a terminal model outcome, not a transport interruption.

Missing terminal evidence returns `*StreamInterruptedError` wrapping
`io.ErrUnexpectedEOF`. Transport read failures preserve their underlying cause.
Use `errors.As` for interruption metadata (protocol, response ID when available,
and whether a callback returned successfully), and `errors.Is` for causes.
Partial content stays in the caller's accumulator, not in the error. Callback
errors are returned unchanged; cancellation, event decoding, and provider API
errors remain distinguishable from interruption. Never execute incomplete tool
arguments or treat partial native content as a resumable checkpoint.

`WithRetry(n)` remains opt-in and shares one budget of `n` additional attempts
across eligible HTTP statuses and narrowly recognized transient failures from
request establishment. It does not retry successful-response body consumption
or any opened stream. Context cancellation/deadline, permanent DNS/TLS/config
failures, ambiguous EOF, and unclassified transport failures are excluded.
Replaying a POST may duplicate server work or billing; no exactly-once guarantee
is provided.

SSE parsing follows the event-stream format: events end at a blank line,
`data:` accepts zero or one space after the colon, multiple `data` fields join
with newlines, comments and other fields are ignored, and an unterminated event
at EOF is discarded. Events are limited to 4 MiB.

A Chat/FIM event carrying a non-null top-level `error` object returns
`*APIError` with `StatusCode` 200 (the real HTTP status) and the provider's
message, type, param, and code. It is never delivered to the callback or
retried, and a following `[DONE]` does not turn it into success.

Anthropic tool input must be a JSON object. Streamed `input_json_delta` data is
authoritative when present; otherwise the `content_block_start` input is used,
and absent input becomes `{}`. Invalid input, or input deltas for unknown or
non-tool blocks, fail the stream before final replay content is emitted. A
response stopped by `max_tokens` is the exception: input truncated mid-JSON
becomes `{}` in the replay and the stream finishes with `length`.

### Resumable Responses streaming

`ChatBuilder.ResumeStream(n)` opts one Responses stream into native recovery.
The library sends `background: true` and `store: true`, records the response ID
from `response.created`, and advances a cursor with every event's
`sequence_number`. When the transport fails after the cursor exists and the
provider reports the response as a background response, it reconnects with
`GET <responses path>/{id}?stream=true&starting_after=<sequence_number>` up to
`n` times. Accumulated output and tool-call indices survive the reconnect, and
events at or below the cursor are skipped, so a provider that ignores
`starting_after` cannot duplicate output.

A provider that reports `background: false`, omits `sequence_number`, or never
provides a response ID makes resumption impossible; the original
`*StreamInterruptedError` is returned unchanged. A provider that rejects
`store: true` fails the request instead. DeepSeek ignores background mode, and
OpenRouter's Responses proxy rejects storage, so the capability is only usable
with providers that implement stored background responses. `ResumeAttempts`
reports how many reconnects were made, and `ResumeError` carries the last
reconnect failure.
Reconnection applies only to the Responses protocol; Chat Completions and
Anthropic streams reject the option, as do `Do` and `DoWithContext`. Because
`store: true` is set, the provider retains the request and output. A background
response keeps generating after the connection closes, so when a resumable
stream ends without a terminal event (context cancellation, a handler error, or
exhausted or failed reconnects) the library sends
`POST <responses path>/{id}/cancel`. The request is best-effort: it uses a
5-second timeout detached from the caller's cancelled context, and its result is
ignored. Streams that reach `response.completed`, `response.incomplete`, or
`response.failed` are not cancelled.

Retry means a new request attempt; resume means reconnecting to the same server
response (opt in on Responses with `ResumeStream`); `Continue()` means a new
prefix generation, not transparent network recovery. See the README streaming
example for retaining partial results while inspecting interruption errors.

## Sources

- [Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion)
- [Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode)
- [Tool Calls](https://api-docs.deepseek.com/guides/tool_calls)
- [JSON Output](https://api-docs.deepseek.com/guides/json_mode)
- [Chat Prefix Completion](https://api-docs.deepseek.com/guides/chat_prefix_completion)
- [FIM Completion](https://api-docs.deepseek.com/guides/fim_completion)
- [Vision](https://api-docs.deepseek.com/guides/vision)
- [Error Codes](https://api-docs.deepseek.com/quick_start/error_codes)