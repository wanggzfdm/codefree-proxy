package main

import (
	"bufio"
	"context"
	"crypto/aes"
	"crypto/cipher"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"regexp"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

// ----------------------------------------------------------------------------
// Leveled logger (zero-dependency). Level controlled via LOG_LEVEL env var.
// Sensitive payloads are only ever emitted at DEBUG level.
// ----------------------------------------------------------------------------

type logLevel int32

const (
	levelDebug logLevel = iota
	levelInfo
	levelWarn
	levelError
)

var currentLevel atomic.Int32

func parseLogLevel(s string) logLevel {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "debug":
		return levelDebug
	case "warn", "warning":
		return levelWarn
	case "error":
		return levelError
	default:
		return levelInfo
	}
}

func initLogger() {
	currentLevel.Store(int32(parseLogLevel(os.Getenv("LOG_LEVEL"))))
}

func logEnabled(l logLevel) bool {
	return l >= logLevel(currentLevel.Load())
}

func logf(l logLevel, tag, format string, args ...interface{}) {
	if !logEnabled(l) {
		return
	}
	ts := time.Now().Format("2006-01-02 15:04:05")
	msg := fmt.Sprintf(format, args...)
	out := os.Stdout
	if l >= levelWarn {
		out = os.Stderr
	}
	fmt.Fprintf(out, "%s [%s] %s\n", ts, tag, msg)
}

func logDebug(format string, args ...interface{}) { logf(levelDebug, "DEBUG", format, args...) }
func logInfo(format string, args ...interface{})  { logf(levelInfo, "INFO", format, args...) }
func logWarn(format string, args ...interface{})  { logf(levelWarn, "WARN", format, args...) }
func logError(format string, args ...interface{}) { logf(levelError, "ERROR", format, args...) }

// ----------------------------------------------------------------------------
// Config & credentials
// ----------------------------------------------------------------------------

type Config struct {
	BaseURL string `json:"baseUrl"`
}

const (
	AESDecryptKey = "Xtpa6sS&+D.NAo%CP8LA:7pk"
	AESDecryptIV  = "%1KJIrl3!XUxr04V"
)

func decryptAPIKey(ciphertextB64 string) (string, error) {
	encrypted, err := base64.StdEncoding.DecodeString(ciphertextB64)
	if err != nil {
		return "", err
	}

	block, err := aes.NewCipher([]byte(AESDecryptKey))
	if err != nil {
		return "", err
	}

	if len(encrypted) == 0 || len(encrypted)%aes.BlockSize != 0 {
		return "", fmt.Errorf("invalid ciphertext length")
	}

	mode := cipher.NewCBCDecrypter(block, []byte(AESDecryptIV))
	mode.CryptBlocks(encrypted, encrypted)

	// Remove PKCS7 padding
	padding := int(encrypted[len(encrypted)-1])
	if padding > len(encrypted) || padding == 0 {
		return "", fmt.Errorf("invalid padding")
	}
	plaintext := encrypted[:len(encrypted)-padding]

	return string(plaintext), nil
}

type Credentials struct {
	AccessToken string `json:"access_token"`
	IDToken     string `json:"id_token"`
	APIKey      string `json:"apikey"`
	BaseURL     string `json:"baseUrl"`
}

type OpenAIChatRequest struct {
	Model         string          `json:"model"`
	Messages      []OpenAIMessage `json:"messages"`
	Temperature   float64         `json:"temperature,omitempty"`
	TopP          float64         `json:"top_p,omitempty"`
	MaxTokens     int             `json:"max_tokens,omitempty"`
	Stream        bool            `json:"stream,omitempty"`
	StreamOptions StreamOptions   `json:"stream_options,omitempty"`
	// Tools and ToolChoice are forwarded verbatim to the backend so agentic
	// clients (e.g. opencode) can drive function calling. They are kept as raw
	// JSON to avoid lossy round-tripping of fields the proxy does not interpret.
	Tools      json.RawMessage `json:"tools,omitempty"`
	ToolChoice json.RawMessage `json:"tool_choice,omitempty"`
}

type StreamOptions struct {
	IncludeUsage bool `json:"include_usage,omitempty"`
}

type OpenAIMessage struct {
	Role    string      `json:"role"`
	Content interface{} `json:"content"`
	// Tool-calling fields. ToolCalls is present on assistant messages that
	// invoke functions; ToolCallID/Name appear on "tool" role result messages.
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
	Name       string          `json:"name,omitempty"`
}

type OpenAIChatResponse struct {
	ID      string     `json:"id"`
	Object  string     `json:"object"`
	Created int64      `json:"created"`
	Model   string     `json:"model"`
	Choices []Choice   `json:"choices"`
	Usage   *UsageInfo `json:"usage,omitempty"`
}

// ============================================================================
// Responses API (OpenAI new endpoint) types & support
// Codex 使用 /v1/responses 端点，需要适配
// ============================================================================

// OpenAIResponsesRequest represents a request to /v1/responses
type OpenAIResponsesRequest struct {
	Model           string          `json:"model"`
	Input           json.RawMessage `json:"input"`
	Instructions    string          `json:"instructions,omitempty"`
	Stream          bool            `json:"stream,omitempty"`
	MaxOutputTokens int             `json:"max_output_tokens,omitempty"`
	Temperature     float64         `json:"temperature,omitempty"`
	TopP            float64         `json:"top_p,omitempty"`
	Tools           json.RawMessage `json:"tools,omitempty"`
	ToolChoice      json.RawMessage `json:"tool_choice,omitempty"`
}

// ResponsesContentItem is a content item in a Responses API output message
type ResponsesContentItem struct {
	Type        string `json:"type"`
	Text        string `json:"text,omitempty"`
	Annotations []any  `json:"annotations,omitempty"`
}

// ResponsesOutputMessage is an output message in a Responses API response
type ResponsesOutputMessage struct {
	Type    string                 `json:"type"`
	ID      string                 `json:"id"`
	Role    string                 `json:"role"`
	Content []ResponsesContentItem `json:"content"`
}

// OpenAIResponsesResponse represents a response from /v1/responses
type OpenAIResponsesResponse struct {
	ID      string                   `json:"id"`
	Object  string                   `json:"object"`
	Created int64                    `json:"created"`
	Model   string                   `json:"model"`
	Output  []ResponsesOutputMessage `json:"output"`
	Usage   *UsageInfo               `json:"usage,omitempty"`
}

type Choice struct {
	Index        int            `json:"index"`
	Delta        *OpenAIDelta   `json:"delta,omitempty"`
	Message      *OpenAIMessage `json:"message,omitempty"`
	FinishReason *string        `json:"finish_reason,omitempty"`
}

type OpenAIDelta struct {
	Role      string          `json:"role,omitempty"`
	Content   string          `json:"content"`
	ToolCalls json.RawMessage `json:"tool_calls,omitempty"`
}

type UsageInfo struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type CodeFreeClient struct {
	baseURL      string
	userId       string
	apiKey       string
	httpClient   *http.Client
	streamClient *http.Client
}

type CodeFreeServer struct {
	client *CodeFreeClient
	port   string
	apiKey string
}

const (
	sourceChatCompletions = "chat_completions"
	sourceResponses       = "responses"
)

// InternalChatRequest is the normalized request shape used by both public
// endpoints before bridging to the CodeFree Chat-Completions-like upstream.
type InternalChatRequest struct {
	Model       string
	Messages    []ChatMessage
	Stream      bool
	Temperature float64
	TopP        float64
	MaxTokens   int
	Tools       json.RawMessage
	ToolChoice  json.RawMessage
	SourceAPI   string
}

// sharedTransport is a tuned, reusable transport. Creating a transport per
// request would defeat connection pooling, so a single instance is shared by
// both the REST and streaming clients.
func newSharedTransport() *http.Transport {
	return &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		MaxIdleConns:          100,
		MaxIdleConnsPerHost:   20,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ForceAttemptHTTP2:     true,
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
	}
}

func NewCodeFreeClient(baseURL, userId, apiKey string) *CodeFreeClient {
	transport := newSharedTransport()
	return &CodeFreeClient{
		baseURL: baseURL,
		userId:  userId,
		apiKey:  apiKey,
		httpClient: &http.Client{
			Transport: transport,
			Timeout:   120 * time.Second,
		},
		streamClient: &http.Client{
			Transport: transport,
			// Bounded timeout so a stalled stream cannot hang forever. Long
			// enough to cover model "thinking" plus token generation.
			Timeout: 10 * time.Minute,
		},
	}
}

func CreateClientFromCreds(creds *Credentials) *CodeFreeClient {
	baseURL := creds.BaseURL
	if baseURL == "" {
		baseURL = "https://www.srdcloud.cn"
	}
	userId := creds.IDToken
	apiKey := creds.APIKey
	if apiKey != "" {
		if decryptedKey, err := decryptAPIKey(apiKey); err == nil {
			apiKey = decryptedKey
		}
	}
	return NewCodeFreeClient(baseURL, userId, apiKey)
}

func LoadCredentials() (*Credentials, error) {
	credPaths := []string{
		os.Getenv("HOME") + "/.codefree-cli/oauth_creds.json",
		os.Getenv("HOME") + "/.local/share/codefree-cli/credentials",
	}
	if p := os.Getenv("CODEFREE_CRED_PATH"); p != "" {
		credPaths = append([]string{p}, credPaths...)
	}
	if idToken := os.Getenv("CODEFREE_ID_TOKEN"); idToken != "" {
		if apiKey := os.Getenv("CODEFREE_API_KEY"); apiKey != "" {
			return &Credentials{IDToken: idToken, APIKey: apiKey}, nil
		}
	}

	for _, path := range credPaths {
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		var creds Credentials
		if err := json.Unmarshal(data, &creds); err != nil {
			continue
		}
		if creds.IDToken != "" && creds.APIKey != "" {
			return &creds, nil
		}
	}
	return nil, fmt.Errorf("credentials not found in any default location")
}

func LoadConfig() (*Config, error) {
	configPaths := []string{
		os.Getenv("HOME") + "/.codefree-o/.local/share/codefree.json",
	}
	if p := os.Getenv("CODEFREE_CONFIG_PATH"); p != "" {
		configPaths = append([]string{p}, configPaths...)
	}
	for _, path := range configPaths {
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		var config Config
		if err := json.Unmarshal(data, &config); err != nil {
			continue
		}
		if config.BaseURL == "" {
			config.BaseURL = "https://www.srdcloud.cn"
		}
		return &config, nil
	}
	return &Config{BaseURL: "https://www.srdcloud.cn"}, nil
}

func convertOpenAIMessages(messages []OpenAIMessage) []ChatMessage {
	result := make([]ChatMessage, len(messages))
	for i, msg := range messages {
		// 直接传递原始内容，支持文本和多模态，并保留工具调用相关字段，
		// 否则 agentic 客户端的多轮工具对话历史会被破坏。
		result[i] = ChatMessage{
			Role:       msg.Role,
			Content:    msg.Content,
			ToolCalls:  msg.ToolCalls,
			ToolCallID: msg.ToolCallID,
			Name:       msg.Name,
		}
	}
	return result
}

func stripCodexTags(content string) string {
	reCommentary := regexp.MustCompile(`(?s)<commentary>.*?</commentary>\s*`)
	content = reCommentary.ReplaceAllString(content, "")

	reToolCode := regexp.MustCompile(`(?s)<tool_code>.*?</tool_code>\s*`)
	content = reToolCode.ReplaceAllString(content, "")

	content = strings.TrimSpace(content)
	return content
}

func filterCodexTags(chunk string, inside *bool) string {
	var result strings.Builder
	for i := 0; i < len(chunk); {
		if !*inside {
			if strings.HasPrefix(chunk[i:], "<commentary>") {
				*inside = true
				i += len("<commentary>")
			} else if strings.HasPrefix(chunk[i:], "<tool_code>") {
				*inside = true
				i += len("<tool_code>")
			} else {
				result.WriteByte(chunk[i])
				i++
			}
		} else {
			if strings.HasPrefix(chunk[i:], "</commentary>") {
				*inside = false
				i += len("</commentary>")
			} else if strings.HasPrefix(chunk[i:], "</tool_code>") {
				*inside = false
				i += len("</tool_code>")
			} else {
				i++
			}
		}
	}
	return result.String()
}

// hasToolCalls reports whether a raw tool_calls JSON value carries actual
// content (i.e. is neither absent nor an empty/null array).
func hasToolCalls(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return false
	}
	trimmed := strings.TrimSpace(string(raw))
	switch trimmed {
	case "", "null", "[]", "{}":
		return false
	}
	return true
}

// hasImageParts checks whether content is a multimodal content array that
// contains image parts (image_url or input_image). When images are present the
// content must be forwarded as an array rather than flattened to a string.
func hasImageParts(content interface{}) bool {
	parts, ok := content.([]interface{})
	if !ok {
		return false
	}
	for _, part := range parts {
		if m, ok := part.(map[string]interface{}); ok {
			partType, _ := m["type"].(string)
			if partType == "image_url" || partType == "input_image" {
				return true
			}
		}
	}
	return false
}

func normalizeModelName(model string) string {
	if strings.HasPrefix(model, "codefree/") {
		return strings.TrimPrefix(model, "codefree/")
	}
	return model
}

func rawJSON(v interface{}) json.RawMessage {
	if v == nil {
		return nil
	}
	b, err := json.Marshal(v)
	if err != nil {
		return nil
	}
	return b
}

// convertResponsesInput converts the Responses API input field into chat
// messages. It accepts the documented string/object/array shapes, preserves
// function-call history, maps developer to system, and never emits empty
// metadata-only messages because the upstream rejects those with 400.
func convertResponsesInput(input json.RawMessage, instructions string) []ChatMessage {
	var messages []ChatMessage
	if strings.TrimSpace(instructions) != "" {
		messages = append(messages, ChatMessage{Role: "system", Content: instructions})
	}

	if len(strings.TrimSpace(string(input))) == 0 || strings.TrimSpace(string(input)) == "null" {
		return messages
	}

	var inputStr string
	if err := json.Unmarshal(input, &inputStr); err == nil {
		return appendIfMessageNonEmpty(messages, ChatMessage{Role: "user", Content: inputStr})
	}

	var items []map[string]interface{}
	if err := json.Unmarshal(input, &items); err == nil {
		for _, item := range items {
			messages = appendResponsesItem(messages, item)
		}
		return messages
	}

	var item map[string]interface{}
	if err := json.Unmarshal(input, &item); err == nil {
		messages = appendResponsesItem(messages, item)
		return messages
	}

	return appendIfMessageNonEmpty(messages, ChatMessage{Role: "user", Content: string(input)})
}

func appendIfMessageNonEmpty(messages []ChatMessage, msg ChatMessage) []ChatMessage {
	if msg.Role == "" {
		msg.Role = "user"
	}
	if msg.Role == "developer" {
		msg.Role = "system"
	}
	if hasToolCalls(msg.ToolCalls) || strings.TrimSpace(msg.ToolCallID) != "" {
		return append(messages, msg)
	}
	switch v := msg.Content.(type) {
	case nil:
		return messages
	case string:
		if strings.TrimSpace(v) == "" {
			return messages
		}
	case []interface{}:
		if len(v) == 0 {
			return messages
		}
	}
	return append(messages, msg)
}

func appendResponsesItem(messages []ChatMessage, item map[string]interface{}) []ChatMessage {
	itemType, _ := item["type"].(string)
	role, _ := item["role"].(string)
	if role == "developer" {
		role = "system"
	}

	switch itemType {
	case "message":
		if role == "" {
			role = "user"
		}
		return appendIfMessageNonEmpty(messages, ChatMessage{Role: role, Content: normalizeResponsesContent(item["content"])})

	case "function_call":
		name, _ := item["name"].(string)
		if strings.TrimSpace(name) == "" {
			logDebug("Responses input function_call without name ignored")
			return messages
		}
		callID, _ := item["call_id"].(string)
		if callID == "" {
			callID, _ = item["id"].(string)
		}
		if callID == "" {
			callID = fmt.Sprintf("call_%d", time.Now().UnixNano())
		}
		args := item["arguments"]
		argStr := "{}"
		switch v := args.(type) {
		case string:
			if strings.TrimSpace(v) != "" {
				argStr = v
			}
		case nil:
			// keep {}
		default:
			if b, err := json.Marshal(v); err == nil {
				argStr = string(b)
			}
		}
		toolCalls, _ := json.Marshal([]map[string]interface{}{{
			"id":   callID,
			"type": "function",
			"function": map[string]interface{}{
				"name":      name,
				"arguments": argStr,
			},
		}})
		return appendIfMessageNonEmpty(messages, ChatMessage{Role: "assistant", Content: "", ToolCalls: toolCalls})

	case "function_call_output":
		callID, _ := item["call_id"].(string)
		content := normalizeResponsesContent(item["output"])
		return appendIfMessageNonEmpty(messages, ChatMessage{Role: "tool", ToolCallID: callID, Content: content})

	case "reasoning":
		logDebug("Responses reasoning item ignored during chat bridge")
		return messages
	}

	if role == "" {
		role = "user"
	}
	if content, ok := item["content"]; ok {
		return appendIfMessageNonEmpty(messages, ChatMessage{Role: role, Content: normalizeResponsesContent(content)})
	}
	if text, ok := item["text"]; ok {
		return appendIfMessageNonEmpty(messages, ChatMessage{Role: role, Content: normalizeResponsesContent(text)})
	}
	return messages
}

// convertResponsesImageParts converts Responses API content parts to Chat
// Completions format so the backend can understand them.
//   - input_image  → image_url  (with image_url as object containing "url")
//   - input_text   → text
func convertResponsesImageParts(parts []interface{}) []interface{} {
	out := make([]interface{}, 0, len(parts))
	for _, part := range parts {
		m, ok := part.(map[string]interface{})
		if !ok {
			out = append(out, part)
			continue
		}
		partType, _ := m["type"].(string)
		switch partType {
		case "input_image":
			imageURL, _ := m["image_url"].(string)
			imageObj := map[string]interface{}{"url": imageURL}
			if detail, ok := m["detail"].(string); ok && detail != "" {
				imageObj["detail"] = detail
			}
			out = append(out, map[string]interface{}{
				"type":      "image_url",
				"image_url": imageObj,
			})
		case "input_text":
			item := map[string]interface{}{"type": "text"}
			if text, ok := m["text"].(string); ok {
				item["text"] = text
			}
			out = append(out, item)
		default:
			out = append(out, part)
		}
	}
	return out
}

func normalizeResponsesContent(content interface{}) interface{} {
	switch v := content.(type) {
	case string:
		return v
	case []interface{}:
		if hasImageParts(v) {
			return convertResponsesImageParts(v)
		}
		var parts []string
		for _, part := range v {
			m, ok := part.(map[string]interface{})
			if !ok {
				parts = append(parts, fmt.Sprint(part))
				continue
			}
			partType, _ := m["type"].(string)
			switch partType {
			case "input_text", "output_text", "text":
				if text, ok := m["text"].(string); ok {
					parts = append(parts, text)
				}
			default:
				if text, ok := m["text"].(string); ok {
					parts = append(parts, text)
				} else if b, err := json.Marshal(m); err == nil {
					parts = append(parts, string(b))
				}
			}
		}
		return strings.Join(parts, "\n")
	case map[string]interface{}:
		if text, ok := v["text"].(string); ok {
			return text
		}
		if output, ok := v["output"]; ok {
			return normalizeResponsesContent(output)
		}
		if b, err := json.Marshal(v); err == nil {
			return string(b)
		}
	}
	return fmt.Sprint(content)
}

func jsonArrayLen(raw json.RawMessage) int {
	if !hasToolCalls(raw) {
		return 0
	}
	var items []interface{}
	if err := json.Unmarshal(raw, &items); err != nil {
		return 0
	}
	return len(items)
}

// convertResponsesTools maps Responses API function tools to Chat Completions
// tools. Built-in Responses tools are intentionally filtered because the
// CodeFree upstream only understands Chat-Completions-like function tools.
func convertResponsesTools(raw json.RawMessage) (json.RawMessage, map[string]bool) {
	allowed := map[string]bool{}
	if !hasToolCalls(raw) {
		return nil, allowed
	}
	var tools []map[string]interface{}
	if err := json.Unmarshal(raw, &tools); err != nil {
		logDebug("Responses tools are not an array; forwarding raw tools")
		return raw, allowed
	}
	converted := make([]map[string]interface{}, 0, len(tools))
	for _, t := range tools {
		if typ, _ := t["type"].(string); typ != "function" {
			logDebug("Responses built-in/unsupported tool filtered: type=%v", t["type"])
			continue
		}
		if fnRaw, ok := t["function"]; ok {
			if fn, ok := fnRaw.(map[string]interface{}); ok {
				if name, ok := fn["name"].(string); ok {
					allowed[name] = true
				}
			}
			converted = append(converted, t)
			continue
		}
		fn := map[string]interface{}{}
		for _, key := range []string{"name", "description", "parameters", "strict"} {
			if val, ok := t[key]; ok {
				fn[key] = val
			}
		}
		name, ok := fn["name"].(string)
		if !ok || strings.TrimSpace(name) == "" {
			continue
		}
		allowed[name] = true
		converted = append(converted, map[string]interface{}{"type": "function", "function": fn})
	}
	if len(converted) == 0 {
		return nil, allowed
	}
	b, _ := json.Marshal(converted)
	return b, allowed
}

// stripCodexInternalTags removes all Codex-internal XML blocks and orphaned
// XML fragments from system messages. These are massive and irrelevant.
func stripCodexInternalTags(content string) string {
	// Known block tags to remove (with their entire content)
	tags := []string{"<permissions instructions>", "<collaboration_mode>",
		"<skills_instructions>", "<plugins_instructions>", "<model_switch>"}
	endTags := []string{"</permissions instructions>", "</collaboration_mode>",
		"</skills_instructions>", "</plugins_instructions>", "</model_switch>"}

	for i, startTag := range tags {
		endTag := endTags[i]
		for {
			start := strings.Index(content, startTag)
			if start == -1 {
				break
			}
			end := strings.Index(content[start:], endTag)
			if end == -1 {
				break
			}
			content = content[:start] + content[start+end+len(endTag):]
		}
	}

	// Remove orphaned closing tags and other XML remnants
	orphaned := []string{"</collaboration_mode>", "</skills_instructions>",
		"</plugins_instructions>", "</permissions instructions>", "</model_switch>",
		"</environment_context>", "<environment_context>", "</filesystem>", "<filesystem>",
		"</workspace_roots>", "<workspace_roots>", "</permission_profile>",
		"<permission_profile", "</file_system>", "<file_system",
		"<current_date>", "</current_date>", "<timezone>", "</timezone>",
		"<cwd>", "</cwd>", "<shell>", "</shell>"}
	for _, tag := range orphaned {
		content = strings.ReplaceAll(content, tag, "")
	}

	// Clean up: remove lines that are just orphaned XML attribute text or empty
	var cleanLines []string
	for _, line := range strings.Split(content, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		// Skip lines that look like XML tag remnants
		if strings.HasPrefix(line, "<") || strings.HasPrefix(line, "`") &&
			strings.Contains(line, "change it") {
			continue
		}
		// Skip orphaned XML-like attribute lines
		if strings.Contains(line, "=\"") && strings.Contains(line, "type=\"") {
			continue
		}
		cleanLines = append(cleanLines, line)
	}
	return strings.TrimSpace(strings.Join(cleanLines, "\n"))
}

// simplifyEnvContext strips the verbose XML from environment_context messages,
// keeping only the essential cwd and shell info.
func simplifyEnvContext(content string) string {
	if !strings.HasPrefix(content, "<environment_context>") {
		return content
	}
	// Extract just the cwd if present
	if idx := strings.Index(content, "<cwd>"); idx != -1 {
		if endIdx := strings.Index(content[idx:], "</cwd>"); endIdx != -1 {
			cwd := content[idx+5 : idx+endIdx]
			return "Current working directory: " + cwd
		}
	}
	return "Current working directory information provided."
}

// stripImageData removes inline base64 image data from content, which can be
// hundreds of KB and blow through context windows.
func stripImageData(content string) string {
	for {
		start := strings.Index(content, `<image name=`)
		if start == -1 {
			start = strings.Index(content, `"input_image"`)
			if start == -1 {
				break
			}
		}
		end := strings.Index(content, `</image>`)
		if end == -1 {
			end = strings.Index(content, `"input_image"}]`)
			if end == -1 {
				break
			}
			end += len(`"input_image"}]`)
		} else {
			end += len(`</image>`)
		}
		content = content[:start] + "[Image attachment - removed to fit context window]" + content[end:]
	}
	return content
}

// deduplicateResponsesMessages cleans up the bridged messages from Responses API:
// 1. Strips Codex-internal XML instructions from system messages
// 2. Removes duplicated environment_context-only user messages (keep only last, simplified)
// 3. Strips inline base64 image data
// 4. Merges consecutive same-role messages
// 5. Merges all system messages into a single one at the front (many upstream
//    APIs reject multiple system messages, especially at non-initial positions).
// This is necessary because Codex sends massive system prompts and image data
// that exceed the upstream model's context window.
func deduplicateResponsesMessages(messages []ChatMessage) []ChatMessage {
	if len(messages) <= 2 {
		return messages
	}

	isEnvCtx := func(msg ChatMessage) bool {
		return msg.Role == "user" && strings.HasPrefix(contentToString(msg.Content), "<environment_context>")
	}
	isInstructions := func(msg ChatMessage) bool {
		s := contentToString(msg.Content)
		return msg.Role == "system" && (strings.Contains(s, "<permissions instructions>") ||
			strings.Contains(s, "<collaboration_mode>") ||
			strings.Contains(s, "<skills_instructions>") ||
			strings.Contains(s, "<plugins_instructions>"))
	}

	var seenLastEnvCtx, seenLastInstr bool
	result := make([]ChatMessage, 0, len(messages))

	for i := len(messages) - 1; i >= 0; i-- {
		msg := messages[i]
		if isEnvCtx(msg) {
			if !seenLastEnvCtx {
				seenLastEnvCtx = true
				msg.Content = simplifyEnvContext(contentToString(msg.Content))
				result = append([]ChatMessage{msg}, result...)
			}
			continue
		}
		if isInstructions(msg) {
			if !seenLastInstr {
				seenLastInstr = true
				msg.Content = stripCodexInternalTags(contentToString(msg.Content))
				if strings.TrimSpace(contentToString(msg.Content)) != "" {
					result = append([]ChatMessage{msg}, result...)
				}
			}
			continue
		}
		if hasImageParts(msg.Content) {
			result = append([]ChatMessage{msg}, result...)
			continue
		}
		msg.Content = stripImageData(contentToString(msg.Content))
		msg.Content = stripCodexInternalTags(contentToString(msg.Content))
		if strings.TrimSpace(contentToString(msg.Content)) != "" {
			result = append([]ChatMessage{msg}, result...)
		}
	}

	merged := make([]ChatMessage, 0, len(result))
	for _, msg := range result {
		if len(merged) > 0 && merged[len(merged)-1].Role == msg.Role &&
			!hasImageParts(merged[len(merged)-1].Content) && !hasImageParts(msg.Content) {
			prev := contentToString(merged[len(merged)-1].Content)
			curr := contentToString(msg.Content)
			merged[len(merged)-1].Content = prev + "\n" + curr
		} else {
			msg.ToolCalls = nil
			msg.ToolCallID = ""
			msg.Name = ""
			merged = append(merged, msg)
		}
	}

	// Merge all system messages into a single one at the front.
	var sysContents []string
	nonSys := make([]ChatMessage, 0, len(merged))
	for _, msg := range merged {
		if msg.Role == "system" && !hasImageParts(msg.Content) {
			sysContents = append(sysContents, contentToString(msg.Content))
		} else {
			nonSys = append(nonSys, msg)
		}
	}
	if len(sysContents) > 0 {
		sysMsg := ChatMessage{Role: "system", Content: strings.Join(sysContents, "\n\n")}
		merged = append([]ChatMessage{sysMsg}, nonSys...)
	} else {
		merged = nonSys
	}

	logDebug("Responses messages dedup: %d -> %d", len(messages), len(merged))
	return merged
}

func convertResponsesToolChoice(raw json.RawMessage, allowed map[string]bool) json.RawMessage {
	if !hasToolCalls(raw) {
		return nil
	}
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == `"auto"` || trimmed == `"none"` || trimmed == `"required"` {
		return raw
	}
	var choice map[string]interface{}
	if err := json.Unmarshal(raw, &choice); err != nil {
		return raw
	}
	if typ, _ := choice["type"].(string); typ == "function" {
		if fnRaw, ok := choice["function"]; ok {
			if fn, ok := fnRaw.(map[string]interface{}); ok {
				if name, ok := fn["name"].(string); ok && len(allowed) > 0 && !allowed[name] {
					logDebug("Responses tool_choice %s filtered; downgraded to auto", name)
					return json.RawMessage(`"auto"`)
				}
			}
			return raw
		}
		if name, ok := choice["name"].(string); ok {
			if len(allowed) > 0 && !allowed[name] {
				logDebug("Responses tool_choice %s filtered; downgraded to auto", name)
				return json.RawMessage(`"auto"`)
			}
			b, _ := json.Marshal(map[string]interface{}{"type": "function", "function": map[string]interface{}{"name": name}})
			return b
		}
	}
	return nil
}

func buildInternalFromResponses(req OpenAIResponsesRequest) InternalChatRequest {
	tools, allowed := convertResponsesTools(req.Tools)
	toolChoice := convertResponsesToolChoice(req.ToolChoice, allowed)
	messages := convertResponsesInput(req.Input, req.Instructions)
	messages = deduplicateResponsesMessages(messages)
	logDebug("Responses bridge model=%s messages=%d (after dedup) tools_in=%d tools_out=%d tool_choice=%v", req.Model, len(messages), jsonArrayLen(req.Tools), jsonArrayLen(tools), hasToolCalls(toolChoice))
	return InternalChatRequest{
		Model:       normalizeModelName(req.Model),
		Messages:    messages,
		Stream:      req.Stream,
		Temperature: req.Temperature,
		TopP:        req.TopP,
		MaxTokens:   req.MaxOutputTokens,
		Tools:       tools,
		ToolChoice:  toolChoice,
		SourceAPI:   sourceResponses,
	}
}

func buildInternalFromChat(req OpenAIChatRequest) InternalChatRequest {
	return InternalChatRequest{
		Model:       normalizeModelName(req.Model),
		Messages:    convertOpenAIMessages(req.Messages),
		Stream:      req.Stream,
		Temperature: req.Temperature,
		TopP:        req.TopP,
		MaxTokens:   req.MaxTokens,
		Tools:       req.Tools,
		ToolChoice:  req.ToolChoice,
		SourceAPI:   sourceChatCompletions,
	}
}

func (s *CodeFreeServer) handleResponses(w http.ResponseWriter, r *http.Request) {
	if !s.checkAuth(r) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		json.NewEncoder(w).Encode(map[string]string{
			"error": map_to_json("invalid_api_key", "Invalid API key"),
		})
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req OpenAIResponsesRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}
	internal := buildInternalFromResponses(req)
	logInfo("Responses request model=%s instructions=%v stream=%v messages=%d from=%s", req.Model, req.Instructions != "", req.Stream, len(internal.Messages), r.RemoteAddr)
	if internal.Stream {
		s.handleResponsesStreaming(w, r, internal)
	} else {
		s.handleResponsesNonStreaming(w, r, internal)
	}
}

func (s *CodeFreeServer) handleResponsesNonStreaming(w http.ResponseWriter, r *http.Request, internal InternalChatRequest) {
	ctx := r.Context()
	upstream, err := s.client.ChatInternal(ctx, internal)
	if err != nil {
		logError("Responses chat error model=%s: %v", internal.Model, err)
		writeUpstreamHTTPError(w, err)
		return
	}
	defer upstream.Close()
	body, err := io.ReadAll(upstream)
	if err != nil {
		logError("Responses read error model=%s: %v", internal.Model, err)
		writeUpstreamHTTPError(w, fmt.Errorf("failed to read upstream response: %w", err))
		return
	}
	var codefreeResp ChatResponse
	if err := json.Unmarshal(body, &codefreeResp); err != nil {
		logError("Invalid upstream response model=%s: %v", internal.Model, err)
		writeUpstreamHTTPError(w, fmt.Errorf("invalid response from backend"))
		return
	}
	resp := buildResponsesCompletedResponse(internal.Model, codefreeResp, fmt.Sprintf("resp_%d", time.Now().UnixNano()))
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func chatResponseContentAndTools(resp ChatResponse) (string, json.RawMessage, string) {
	content := ""
	var toolCalls json.RawMessage
	finishReason := "stop"
	if len(resp.Choices) > 0 {
		ch := resp.Choices[0]
		if ch.Message.Content != "" {
			content = ch.Message.Content
		} else {
			content = ch.Delta.Content
		}
		if hasToolCalls(ch.Message.ToolCalls) {
			toolCalls = ch.Message.ToolCalls
		} else if hasToolCalls(ch.Delta.ToolCalls) {
			toolCalls = ch.Delta.ToolCalls
		}
		if ch.FinishReason != "" {
			finishReason = ch.FinishReason
		} else if hasToolCalls(toolCalls) {
			finishReason = "tool_calls"
		}
	}
	if !hasToolCalls(toolCalls) {
		content = stripCodexTags(content)
	}
	return content, toolCalls, finishReason
}

func usageFromChat(resp ChatResponse, contentLen int) map[string]interface{} {
	usage := map[string]interface{}{
		"input_tokens":  0,
		"output_tokens": contentLen / 4,
		"total_tokens":  contentLen / 4,
	}
	if resp.Usage != nil {
		usage["input_tokens"] = resp.Usage.PromptTokens
		usage["output_tokens"] = resp.Usage.CompletionTokens
		usage["total_tokens"] = resp.Usage.TotalTokens
		// Include legacy names too; some OpenAI-compatible clients expect these.
		usage["prompt_tokens"] = resp.Usage.PromptTokens
		usage["completion_tokens"] = resp.Usage.CompletionTokens
	}
	return usage
}

func buildResponsesCompletedResponse(model string, chatResp ChatResponse, responseID string) map[string]interface{} {
	content, toolCalls, finishReason := chatResponseContentAndTools(chatResp)
	output := buildResponsesOutputItems(content, toolCalls)
	return map[string]interface{}{
		"id":                  responseID,
		"object":              "response",
		"created_at":          time.Now().Unix(),
		"created":             time.Now().Unix(),
		"model":               model,
		"status":              "completed",
		"output":              output,
		"parallel_tool_calls": true,
		"usage":               usageFromChat(chatResp, len(content)),
		"finish_reason":       finishReason,
	}
}

func buildResponsesOutputItems(content string, toolCalls json.RawMessage) []interface{} {
	var output []interface{}
	if hasToolCalls(toolCalls) {
		for _, call := range chatToolCallsToResponses(toolCalls) {
			output = append(output, call)
		}
	}
	if strings.TrimSpace(content) != "" || !hasToolCalls(toolCalls) {
		output = append(output, map[string]interface{}{
			"id":     fmt.Sprintf("msg_%d", time.Now().UnixNano()),
			"type":   "message",
			"role":   "assistant",
			"status": "completed",
			"content": []map[string]interface{}{{
				"type": "output_text",
				"text": content,
			}},
		})
	}
	return output
}

func chatToolCallsToResponses(raw json.RawMessage) []map[string]interface{} {
	var calls []map[string]interface{}
	if err := json.Unmarshal(raw, &calls); err != nil {
		return nil
	}
	out := make([]map[string]interface{}, 0, len(calls))
	for i, call := range calls {
		fn, _ := call["function"].(map[string]interface{})
		name, _ := fn["name"].(string)
		args, _ := fn["arguments"].(string)
		callID, _ := call["id"].(string)
		if callID == "" {
			callID = fmt.Sprintf("call_%d_%d", time.Now().UnixNano(), i)
		}
		out = append(out, map[string]interface{}{
			"id":        callID,
			"type":      "function_call",
			"status":    "completed",
			"call_id":   callID,
			"name":      name,
			"arguments": args,
		})
	}
	return out
}

func writeResponsesSSE(w http.ResponseWriter, flusher http.Flusher, event map[string]interface{}) {
	data, _ := json.Marshal(event)
	fmt.Fprintf(w, "data: %s\n\n", data)
	flusher.Flush()
}

func sendResponsesFailed(w http.ResponseWriter, flusher http.Flusher, responseID, model, message string) {
	writeResponsesSSE(w, flusher, map[string]interface{}{
		"type": "response.failed",
		"response": map[string]interface{}{
			"id":     responseID,
			"object": "response",
			"model":  model,
			"status": "failed",
			"error": map[string]interface{}{
				"type":    "api_error",
				"message": message,
			},
		},
	})
	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
}

func (s *CodeFreeServer) handleResponsesStreaming(w http.ResponseWriter, r *http.Request, internal InternalChatRequest) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported", http.StatusInternalServerError)
		return
	}
	ctx := r.Context()
	upstream, err := s.client.ChatInternal(ctx, internal)
	if err != nil {
		logError("Responses stream open error model=%s: %v", internal.Model, err)
		writeUpstreamHTTPError(w, err)
		return
	}
	defer upstream.Close()

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	reader := bufio.NewReader(upstream)
	var insideCodexTag bool
	responseID := fmt.Sprintf("resp_%d", time.Now().UnixNano())
	itemID := fmt.Sprintf("msg_%d", time.Now().UnixNano()+1)
	partIndex := 0
	var contentBuilder strings.Builder
	var finalChatResp ChatResponse
	var sawTextItem bool
	toolAgg := newToolCallAggregator()

	writeResponsesSSE(w, flusher, map[string]interface{}{
		"type": "response.created",
		"response": map[string]interface{}{
			"id":         responseID,
			"object":     "response",
			"created_at": time.Now().Unix(),
			"created":    time.Now().Unix(),
			"model":      internal.Model,
			"status":     "in_progress",
		},
	})

	for {
		line, err := reader.ReadString('\n')
		if err != nil {
			if err == io.EOF {
				break
			}
			logError("Responses stream read error model=%s: %v", internal.Model, err)
			sendResponsesFailed(w, flusher, responseID, internal.Model, "upstream stream interrupted")
			return
		}
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}
		var chatResp ChatResponse
		if err := json.Unmarshal([]byte(data), &chatResp); err != nil {
			continue
		}
		finalChatResp = chatResp
		if len(chatResp.Choices) == 0 {
			continue
		}
		choice := chatResp.Choices[0]
		if hasToolCalls(choice.Delta.ToolCalls) {
			toolAgg.add(choice.Delta.ToolCalls)
		}
		filteredContent := filterCodexTags(choice.Delta.Content, &insideCodexTag)
		if filteredContent != "" {
			if !sawTextItem {
				sawTextItem = true
				writeResponsesSSE(w, flusher, map[string]interface{}{
					"type":         "response.output_item.added",
					"output_index": 0,
					"item": map[string]interface{}{
						"id":      itemID,
						"type":    "message",
						"role":    "assistant",
						"status":  "in_progress",
						"content": []interface{}{},
					},
				})
				writeResponsesSSE(w, flusher, map[string]interface{}{
					"type":          "response.content_part.added",
					"item_id":       itemID,
					"output_index":  0,
					"content_index": partIndex,
					"part": map[string]interface{}{
						"type": "output_text",
						"text": "",
					},
				})
			}
			contentBuilder.WriteString(filteredContent)
			writeResponsesSSE(w, flusher, map[string]interface{}{
				"type":          "response.output_text.delta",
				"delta":         filteredContent,
				"item_id":       itemID,
				"output_index":  0,
				"content_index": partIndex,
			})
		}
	}

	content := contentBuilder.String()
	toolCalls := toolAgg.raw()
	if sawTextItem {
		writeResponsesSSE(w, flusher, map[string]interface{}{
			"type":          "response.output_text.done",
			"item_id":       itemID,
			"output_index":  0,
			"content_index": partIndex,
			"text":          content,
		})
		writeResponsesSSE(w, flusher, map[string]interface{}{
			"type":          "response.content_part.done",
			"item_id":       itemID,
			"output_index":  0,
			"content_index": partIndex,
			"part": map[string]interface{}{
				"type": "output_text",
				"text": content,
			},
		})
		writeResponsesSSE(w, flusher, map[string]interface{}{
			"type":         "response.output_item.done",
			"output_index": 0,
			"item": map[string]interface{}{
				"id":     itemID,
				"type":   "message",
				"role":   "assistant",
				"status": "completed",
				"content": []map[string]interface{}{{
					"type": "output_text",
					"text": content,
				}},
			},
		})
	}

	outputIndex := 0
	if sawTextItem {
		outputIndex = 1
	}
	for _, call := range chatToolCallsToResponses(toolCalls) {
		writeResponsesSSE(w, flusher, map[string]interface{}{
			"type":         "response.output_item.added",
			"output_index": outputIndex,
			"item":         call,
		})
		writeResponsesSSE(w, flusher, map[string]interface{}{
			"type":         "response.output_item.done",
			"output_index": outputIndex,
			"item":         call,
		})
		outputIndex++
	}

	if finalChatResp.Usage == nil {
		finalChatResp.Usage = &struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		}{CompletionTokens: len(content) / 4, TotalTokens: len(content) / 4}
	}
	completed := buildResponsesCompletedResponse(internal.Model, finalChatResp, responseID)
	completed["output"] = buildResponsesOutputItems(content, toolCalls)
	writeResponsesSSE(w, flusher, map[string]interface{}{
		"type":     "response.completed",
		"response": completed,
	})
	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
}

type toolCallAggregator struct {
	calls map[int]map[string]interface{}
}

func newToolCallAggregator() *toolCallAggregator {
	return &toolCallAggregator{calls: map[int]map[string]interface{}{}}
}

func (a *toolCallAggregator) add(raw json.RawMessage) {
	var deltas []map[string]interface{}
	if err := json.Unmarshal(raw, &deltas); err != nil {
		return
	}
	for fallbackIndex, d := range deltas {
		idx := fallbackIndex
		if f, ok := d["index"].(float64); ok {
			idx = int(f)
		}
		cur := a.calls[idx]
		if cur == nil {
			cur = map[string]interface{}{"type": "function", "function": map[string]interface{}{"name": "", "arguments": ""}}
			a.calls[idx] = cur
		}
		if id, ok := d["id"].(string); ok && id != "" {
			cur["id"] = id
		}
		if typ, ok := d["type"].(string); ok && typ != "" {
			cur["type"] = typ
		}
		fnCur, _ := cur["function"].(map[string]interface{})
		if fnCur == nil {
			fnCur = map[string]interface{}{"name": "", "arguments": ""}
			cur["function"] = fnCur
		}
		if fnDelta, ok := d["function"].(map[string]interface{}); ok {
			if name, ok := fnDelta["name"].(string); ok && name != "" {
				fnCur["name"] = fmt.Sprint(fnCur["name"]) + name
			}
			if args, ok := fnDelta["arguments"].(string); ok && args != "" {
				fnCur["arguments"] = fmt.Sprint(fnCur["arguments"]) + args
			}
		}
	}
}

func (a *toolCallAggregator) raw() json.RawMessage {
	if len(a.calls) == 0 {
		return nil
	}
	out := make([]map[string]interface{}, 0, len(a.calls))
	for i := 0; i < len(a.calls); i++ {
		if call, ok := a.calls[i]; ok {
			out = append(out, call)
		}
	}
	return rawJSON(out)
}

func hasToolMessages(messages []ChatMessage) bool {
	for _, msg := range messages {
		if msg.Role == "tool" || hasToolCalls(msg.ToolCalls) || msg.ToolCallID != "" {
			return true
		}
	}
	return false
}

func sanitizeMessagesForNoTools(messages []ChatMessage) []ChatMessage {
	sanitized := make([]ChatMessage, 0, len(messages))
	for _, msg := range messages {
		switch {
		case msg.Role == "tool":
			content := fmt.Sprintf("Tool result")
			if msg.ToolCallID != "" {
				content += " for " + msg.ToolCallID
			}
			content += ": " + fmt.Sprint(msg.Content)
			sanitized = appendIfMessageNonEmpty(sanitized, ChatMessage{Role: "user", Content: content})
		case hasToolCalls(msg.ToolCalls):
			content := ""
			if msg.Content != nil {
				content = fmt.Sprint(msg.Content)
			}
			if strings.TrimSpace(content) != "" {
				sanitized = appendIfMessageNonEmpty(sanitized, ChatMessage{Role: msg.Role, Content: content})
			}
			sanitized = appendIfMessageNonEmpty(sanitized, ChatMessage{Role: "assistant", Content: "Function call requested: " + string(msg.ToolCalls)})
		default:
			msg.ToolCallID = ""
			msg.ToolCalls = nil
			sanitized = appendIfMessageNonEmpty(sanitized, msg)
		}
	}
	return sanitized
}

func shouldFallbackResponsesWithoutTools(internal InternalChatRequest, status int) bool {
	return status == http.StatusBadRequest &&
		internal.SourceAPI == sourceResponses &&
		(hasToolCalls(internal.Tools) || hasToolCalls(internal.ToolChoice) || hasToolMessages(internal.Messages))
}

// Upstream error classification & retry
// ----------------------------------------------------------------------------

// upstreamError carries the HTTP status from the upstream so callers can decide
// whether a retry makes sense.
type upstreamError struct {
	status int
	body   string
}

func (e *upstreamError) Error() string {
	return fmt.Sprintf("API error: %d - %s", e.status, e.body)
}

// isRetryableStatus reports whether an HTTP status from upstream is worth
// retrying. 429 (rate limit) and 5xx (server) are transient; 401/402/403 are
// terminal credential/quota errors and must not be retried.
func isRetryableStatus(status int) bool {
	if status == http.StatusTooManyRequests {
		return true
	}
	return status >= 500 && status <= 599
}

const (
	maxUpstreamAttempts = 3
	initialBackoff      = 200 * time.Millisecond
)

func (c *CodeFreeClient) Chat(ctx context.Context, model string, messages []ChatMessage, stream bool, temperature float64, topP float64, maxTokens int, tools, toolChoice json.RawMessage) (io.ReadCloser, error) {
	return c.ChatInternal(ctx, InternalChatRequest{
		Model:       model,
		Messages:    messages,
		Stream:      stream,
		Temperature: temperature,
		TopP:        topP,
		MaxTokens:   maxTokens,
		Tools:       tools,
		ToolChoice:  toolChoice,
		SourceAPI:   sourceChatCompletions,
	})
}

// flattenMessageContent ensures every ChatMessage.Content is a plain string.
// The upstream only accepts string content; array-of-parts (Responses API style)
// must be joined before forwarding.
func flattenMessageContent(messages []ChatMessage) []ChatMessage {
	out := make([]ChatMessage, len(messages))
	for i, msg := range messages {
		if hasImageParts(msg.Content) {
			out[i] = msg
		} else {
			msg.Content = contentToString(msg.Content)
			out[i] = msg
		}
	}
	return out
}

func contentToString(content interface{}) string {
	switch v := content.(type) {
	case string:
		return v
	case nil:
		return ""
	case []interface{}:
		var parts []string
		for _, part := range v {
			m, ok := part.(map[string]interface{})
			if !ok {
				parts = append(parts, fmt.Sprint(part))
				continue
			}
			partType, _ := m["type"].(string)
			switch partType {
			case "input_text", "output_text", "text":
				if text, ok := m["text"].(string); ok {
					parts = append(parts, text)
				}
			default:
				if text, ok := m["text"].(string); ok {
					parts = append(parts, text)
				} else if b, err := json.Marshal(m); err == nil {
					parts = append(parts, string(b))
				}
			}
		}
		return strings.Join(parts, "\n")
	default:
		if b, err := json.Marshal(v); err == nil {
			return string(b)
		}
		return fmt.Sprint(v)
	}
}

func (c *CodeFreeClient) ChatInternal(ctx context.Context, internal InternalChatRequest) (io.ReadCloser, error) {
	url := c.baseURL + "/api/acbackend/codechat/v1/completions"
	request := ChatRequest{
		Model:       internal.Model,
		Messages:    flattenMessageContent(internal.Messages),
		Stream:      internal.Stream,
		Temperature: internal.Temperature,
		TopP:        internal.TopP,
		MaxTokens:   internal.MaxTokens,
		Tools:       internal.Tools,
		ToolChoice:  internal.ToolChoice,
	}
	body, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	logDebug("Upstream request source=%s url=%s stream=%v body=%s", internal.SourceAPI, url, internal.Stream, string(body))

	hc := c.httpClient
	if internal.Stream {
		hc = c.streamClient
	}

	backoff := initialBackoff
	var lastErr error

	for attempt := 1; attempt <= maxUpstreamAttempts; attempt++ {
		// Honor client cancellation before each attempt.
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		req, err := http.NewRequestWithContext(ctx, "POST", url, strings.NewReader(string(body)))
		if err != nil {
			return nil, fmt.Errorf("failed to create request: %w", err)
		}

		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("userId", c.userId)
		req.Header.Set("apiKey", c.apiKey)
		req.Header.Set("modelName", internal.Model)
		req.Header.Set("sessionId", fmt.Sprintf("%d", time.Now().UnixNano()))
		req.Header.Set("subService", "cli_chat")
		req.Header.Set("clientType", "codefree-cli")
		req.Header.Set("clientVersion", "0.3.6")
		if internal.Stream {
			req.Header.Set("Accept", "text/event-stream")
		}

		resp, err := hc.Do(req)
		if err != nil {
			// Context cancellation/timeout is terminal; do not retry.
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			lastErr = fmt.Errorf("failed to send request: %w", err)
			logWarn("Upstream request failed (attempt %d/%d): %v", attempt, maxUpstreamAttempts, err)
			if attempt < maxUpstreamAttempts {
				if !sleepWithContext(ctx, backoff) {
					return nil, ctx.Err()
				}
				backoff *= 2
				continue
			}
			return nil, lastErr
		}

		if resp.StatusCode == http.StatusOK {
			return resp.Body, nil
		}

		// Non-200: read body for diagnostics, then close.
		respBody, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		ue := &upstreamError{status: resp.StatusCode, body: string(respBody)}
		lastErr = ue
		logWarn("Upstream returned status %d (attempt %d/%d): %s", resp.StatusCode, attempt, maxUpstreamAttempts, string(respBody))
		if resp.StatusCode == http.StatusBadRequest {
			logDebug("Failed request body (source=%s): %s", internal.SourceAPI, string(body))
		}

		if isRetryableStatus(resp.StatusCode) && attempt < maxUpstreamAttempts {
			if !sleepWithContext(ctx, backoff) {
				return nil, ctx.Err()
			}
			backoff *= 2
			continue
		}
		if shouldFallbackResponsesWithoutTools(internal, resp.StatusCode) {
			logWarn("Responses bridge got upstream 400 with tool-shaped request; retrying once without tools")
			fallback := internal
			fallback.Tools = nil
			fallback.ToolChoice = nil
			fallback.Messages = sanitizeMessagesForNoTools(internal.Messages)
			fallback.SourceAPI = sourceResponses + "_no_tools_fallback"
			if logEnabled(levelDebug) {
				bodyFb, _ := json.Marshal(ChatRequest{
					Model:       fallback.Model,
					Messages:    flattenMessageContent(fallback.Messages),
					Stream:      fallback.Stream,
					Temperature: fallback.Temperature,
					TopP:        fallback.TopP,
					MaxTokens:   fallback.MaxTokens,
					Tools:       fallback.Tools,
					ToolChoice:  fallback.ToolChoice,
				})
				logDebug("Responses fallback request body: %s", string(bodyFb))
			}
			return c.ChatInternal(ctx, fallback)
		}
		// Terminal status (401/402/403/4xx) or attempts exhausted.
		return nil, ue
	}

	return nil, lastErr
}

// sleepWithContext sleeps for d unless ctx is cancelled first. Returns false if
// the context was cancelled during the wait.
func sleepWithContext(ctx context.Context, d time.Duration) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func NewCodeFreeServer(client *CodeFreeClient, port, apiKey string) *CodeFreeServer {
	return &CodeFreeServer{client: client, port: port, apiKey: apiKey}
}

// checkAuth validates the API key from various header formats
func (s *CodeFreeServer) checkAuth(r *http.Request) bool {
	authHeader := r.Header.Get("Authorization")

	// If API key is empty, allow all requests
	if s.apiKey == "" {
		return true
	}

	if authHeader == "" {
		return false
	}

	// Strip "Bearer " prefix if present
	token := strings.TrimPrefix(authHeader, "Bearer ")
	token = strings.TrimSpace(token)

	return token == s.apiKey
}

func (s *CodeFreeServer) handleChat(w http.ResponseWriter, r *http.Request) {
	if !s.checkAuth(r) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		json.NewEncoder(w).Encode(map[string]string{
			"error": map_to_json("invalid_api_key", "Invalid API key"),
		})
		return
	}

	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req OpenAIChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request body", http.StatusBadRequest)
		return
	}

	logInfo("Chat request model=%s messages=%d stream=%v from=%s", req.Model, len(req.Messages), req.Stream, r.RemoteAddr)

	internal := buildInternalFromChat(req)

	if req.Stream {
		s.handleStreaming(w, r, internal.Model, internal.Messages, internal.Temperature, internal.TopP, internal.MaxTokens, internal.Tools, internal.ToolChoice)
	} else {
		s.handleNonStreaming(w, r, internal.Model, internal.Messages, internal.Temperature, internal.TopP, internal.MaxTokens, internal.Tools, internal.ToolChoice)
	}
}

func map_to_json(code, message string) string {
	b, _ := json.Marshal(map[string]string{"code": code, "message": message})
	return string(b)
}

// sendSSEError emits an OpenAI-style error as an SSE event followed by [DONE].
// Used when the stream has already started and we cannot fall back to an HTTP
// error status.
func sendSSEError(w http.ResponseWriter, flusher http.Flusher, message string) {
	payload := map[string]interface{}{
		"error": map[string]interface{}{
			"type":    "api_error",
			"message": message,
		},
	}
	data, _ := json.Marshal(payload)
	fmt.Fprintf(w, "data: %s\n\n", data)
	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
}

func (s *CodeFreeServer) handleStreaming(w http.ResponseWriter, r *http.Request, model string, messages []ChatMessage, temperature float64, topP float64, maxTokens int, tools, toolChoice json.RawMessage) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "Streaming not supported", http.StatusInternalServerError)
		return
	}

	ctx := r.Context()
	stream, err := s.client.Chat(ctx, model, messages, true, temperature, topP, maxTokens, tools, toolChoice)
	if err != nil {
		// No bytes written yet: safe to return a normal HTTP error.
		logError("Stream open error model=%s: %v", model, err)
		writeUpstreamHTTPError(w, err)
		return
	}
	defer stream.Close()

	// Only set streaming headers once the upstream connection succeeded, so a
	// failed open can still produce a clean JSON HTTP error above.
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	reader := bufio.NewReader(stream)
	var cleanContent strings.Builder
	var roleSent bool
	var insideCodexTag bool
	var messageStarted bool

	for {
		line, err := reader.ReadString('\n')
		if err != nil {
			if err == io.EOF {
				break
			}
			logError("Stream read error model=%s: %v", model, err)
			if messageStarted {
				sendSSEError(w, flusher, "upstream stream interrupted")
				return
			}
			writeUpstreamHTTPError(w, err)
			return
		}

		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "data: ") {
			data := strings.TrimPrefix(line, "data: ")
			if data == "[DONE]" {
				flusher.Flush()
				break
			}

			var response ChatResponse
			if err := json.Unmarshal([]byte(data), &response); err != nil {
				// One malformed event should not kill the stream.
				continue
			}

			if len(response.Choices) > 0 {
				backendFinishReason := response.Choices[0].FinishReason
				content := response.Choices[0].Delta.Content
				backendRole := response.Choices[0].Delta.Role
				backendToolCalls := response.Choices[0].Delta.ToolCalls

				filteredContent := filterCodexTags(content, &insideCodexTag)
				if filteredContent != "" {
					cleanContent.WriteString(filteredContent)
				}

				var delta *OpenAIDelta
				var finishReason *string

				// Pass through any non-empty finish reason verbatim (stop,
				// tool_calls, length, ...) so agentic clients know when the
				// model has requested tool execution.
				if backendFinishReason != "" {
					delta = &OpenAIDelta{}
					fr := backendFinishReason
					finishReason = &fr
				} else if hasToolCalls(backendToolCalls) || filteredContent != "" || (backendRole != "" && !roleSent) {
					delta = &OpenAIDelta{Content: filteredContent}
					if backendRole != "" && !roleSent {
						delta.Role = backendRole
						roleSent = true
					}
					// Relay tool-call deltas untouched; the backend already
					// emits OpenAI-shaped tool_calls fragments.
					if hasToolCalls(backendToolCalls) {
						delta.ToolCalls = backendToolCalls
					}
				} else {
					continue
				}

				openAIResp := OpenAIChatResponse{
					ID:      fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano()),
					Object:  "chat.completion.chunk",
					Created: time.Now().Unix(),
					Model:   model,
					Choices: []Choice{{
						Index:        0,
						Delta:        delta,
						FinishReason: finishReason,
					}},
				}

				if finishReason != nil {
					if response.Usage != nil {
						openAIResp.Usage = &UsageInfo{
							PromptTokens:     response.Usage.PromptTokens,
							CompletionTokens: response.Usage.CompletionTokens,
							TotalTokens:      response.Usage.TotalTokens,
						}
					} else {
						clen := cleanContent.Len()
						openAIResp.Usage = &UsageInfo{
							CompletionTokens: clen / 4,
							TotalTokens:      clen / 4,
						}
					}
				}

				jsonData, _ := json.Marshal(openAIResp)
				fmt.Fprintf(w, "data: %s\n\n", jsonData)
				flusher.Flush()
				messageStarted = true
			}
		}
	}

	fmt.Fprintf(w, "data: [DONE]\n\n")
	flusher.Flush()
}

// writeUpstreamHTTPError maps an upstream error to an OpenAI-style JSON error
// response with an appropriate status code.
func writeUpstreamHTTPError(w http.ResponseWriter, err error) {
	status := http.StatusInternalServerError
	var ue *upstreamError
	if errors.As(err, &ue) {
		switch ue.status {
		case http.StatusUnauthorized, http.StatusForbidden:
			status = http.StatusUnauthorized
		case http.StatusPaymentRequired:
			status = http.StatusPaymentRequired
		case http.StatusTooManyRequests:
			status = http.StatusTooManyRequests
		default:
			status = http.StatusBadGateway
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]interface{}{
		"error": map[string]interface{}{
			"type":    "api_error",
			"message": err.Error(),
		},
	})
}

func (s *CodeFreeServer) handleNonStreaming(w http.ResponseWriter, r *http.Request, model string, messages []ChatMessage, temperature float64, topP float64, maxTokens int, tools, toolChoice json.RawMessage) {
	ctx := r.Context()
	stream, err := s.client.Chat(ctx, model, messages, false, temperature, topP, maxTokens, tools, toolChoice)
	if err != nil {
		logError("Chat error model=%s: %v", model, err)
		writeUpstreamHTTPError(w, err)
		return
	}
	defer stream.Close()

	body, err := io.ReadAll(stream)
	if err != nil {
		logError("Response read error model=%s: %v", model, err)
		writeUpstreamHTTPError(w, fmt.Errorf("failed to read upstream response: %w", err))
		return
	}

	var codefreeResp ChatResponse
	if err := json.Unmarshal(body, &codefreeResp); err != nil {
		logError("Invalid upstream response model=%s: %v", model, err)
		writeUpstreamHTTPError(w, fmt.Errorf("invalid response from backend"))
		return
	}

	content := ""
	var toolCalls json.RawMessage
	if len(codefreeResp.Choices) > 0 {
		ch := codefreeResp.Choices[0]
		if ch.Message.Content != "" {
			content = ch.Message.Content
		} else {
			content = ch.Delta.Content
		}
		// Prefer tool_calls from the message; fall back to delta.
		if hasToolCalls(ch.Message.ToolCalls) {
			toolCalls = ch.Message.ToolCalls
		} else if hasToolCalls(ch.Delta.ToolCalls) {
			toolCalls = ch.Delta.ToolCalls
		}
	}

	// Build the assistant message. When the model requested tool calls, relay
	// them and signal finish_reason "tool_calls"; otherwise return text. Tag
	// stripping is skipped when tool calls are present so nothing is mangled.
	respMsg := &OpenAIMessage{Role: "assistant"}
	finishReasonStr := "stop"
	if hasToolCalls(toolCalls) {
		respMsg.ToolCalls = toolCalls
		respMsg.Content = content
		finishReasonStr = "tool_calls"
	} else {
		content = stripCodexTags(content)
		respMsg.Content = content
	}
	// Honor an explicit backend finish_reason when provided.
	if len(codefreeResp.Choices) > 0 && codefreeResp.Choices[0].FinishReason != "" {
		finishReasonStr = codefreeResp.Choices[0].FinishReason
	}

	openAIResp := OpenAIChatResponse{
		ID:      fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano()),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   model,
		Choices: []Choice{{
			Index:        0,
			Message:      respMsg,
			FinishReason: &finishReasonStr,
		}},
	}

	if codefreeResp.Usage != nil {
		openAIResp.Usage = &UsageInfo{
			PromptTokens:     codefreeResp.Usage.PromptTokens,
			CompletionTokens: codefreeResp.Usage.CompletionTokens,
			TotalTokens:      codefreeResp.Usage.TotalTokens,
		}
	} else {
		openAIResp.Usage = &UsageInfo{
			CompletionTokens: len(content) / 4,
			TotalTokens:      len(content) / 4,
		}
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(openAIResp)
}

func (s *CodeFreeServer) handleModels(w http.ResponseWriter, r *http.Request) {
	if !s.checkAuth(r) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		json.NewEncoder(w).Encode(map[string]interface{}{
			"error": map[string]string{
				"code":    "invalid_api_key",
				"message": "Invalid API key",
			},
		})
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()

	url := s.client.baseURL + "/api/acbackend/modelmgr/v1/clients/CLI/versions/0.3.6"
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		http.Error(w, "Failed to create request", http.StatusInternalServerError)
		return
	}

	req.Header.Set("userId", s.client.userId)
	req.Header.Set("apiKey", s.client.apiKey)

	resp, err := s.client.httpClient.Do(req)
	if err != nil {
		logError("Models fetch error: %v", err)
		http.Error(w, "Failed to fetch models", http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		logError("Models fetch returned status %d", resp.StatusCode)
		http.Error(w, "Failed to fetch models from backend", http.StatusBadGateway)
		return
	}

	var backendResp struct {
		Data []struct {
			ModelName   string `json:"modelName"`
			DisplayName string `json:"displayName"`
		} `json:"data"`
	}

	if err := json.NewDecoder(resp.Body).Decode(&backendResp); err != nil {
		http.Error(w, "Failed to parse models response", http.StatusInternalServerError)
		return
	}

	modelsData := make([]map[string]interface{}, len(backendResp.Data))
	for i, m := range backendResp.Data {
		modelsData[i] = map[string]interface{}{
			"id":       m.ModelName,
			"object":   "model",
			"created":  time.Now().Unix(),
			"owned_by": "codefree",
		}
	}

	response := map[string]interface{}{
		"object": "list",
		"data":   modelsData,
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(response)
	logDebug("Models response sent (%d models)", len(modelsData))
}

func (s *CodeFreeServer) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

// recoverMiddleware wraps a handler so a panic in one request cannot crash the
// whole server.
func recoverMiddleware(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if rec := recover(); rec != nil {
				logError("panic recovered in %s %s: %v", r.Method, r.URL.Path, rec)
				// Best-effort error response; header may already be written for
				// streaming, in which case this is a no-op.
				defer func() { _ = recover() }()
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusInternalServerError)
				json.NewEncoder(w).Encode(map[string]interface{}{
					"error": map[string]interface{}{
						"type":    "api_error",
						"message": "internal server error",
					},
				})
			}
		}()
		next(w, r)
	}
}

func (s *CodeFreeServer) Start() {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", recoverMiddleware(s.handleChat))
	mux.HandleFunc("/v1/responses", recoverMiddleware(s.handleResponses))

	mux.HandleFunc("/v1/models", recoverMiddleware(s.handleModels))
	mux.HandleFunc("/models", recoverMiddleware(s.handleModels))
	mux.HandleFunc("/health", recoverMiddleware(s.handleHealth))

	addr := ":" + s.port

	// WriteTimeout intentionally 0: SSE streams can run for minutes while the
	// upstream model produces tokens. ReadHeaderTimeout/ReadTimeout still guard
	// against slow-client (slowloris) stalls.
	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 30 * time.Second,
		ReadTimeout:       60 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	logInfo("CodeFree OpenAI-compatible proxy starting on 0.0.0.0:%s", s.port)
	logInfo("Chat endpoint:   http://localhost:%s/v1/chat/completions", s.port)
	logInfo("Responses endpoint: http://localhost:%s/v1/responses", s.port)

	logInfo("Models endpoint: http://localhost:%s/v1/models", s.port)

	// Graceful shutdown on SIGINT/SIGTERM.
	idleConnsClosed := make(chan struct{})
	go func() {
		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
		sig := <-sigCh
		logInfo("Received signal %v, shutting down gracefully...", sig)

		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if err := srv.Shutdown(ctx); err != nil {
			logError("Graceful shutdown error: %v", err)
		}
		close(idleConnsClosed)
	}()

	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		logError("Server error: %v", err)
		os.Exit(1)
	}

	<-idleConnsClosed
	logInfo("Server stopped")
}

type ChatRequest struct {
	Model       string        `json:"model"`
	Messages    []ChatMessage `json:"messages"`
	Stream      bool          `json:"stream"`
	Temperature float64       `json:"temperature,omitempty"`
	TopP        float64       `json:"top_p,omitempty"`
	MaxTokens   int           `json:"max_tokens,omitempty"`
	// Tools/ToolChoice are forwarded verbatim so the backend can drive
	// function calling for agentic clients.
	Tools      json.RawMessage `json:"tools,omitempty"`
	ToolChoice json.RawMessage `json:"tool_choice,omitempty"`
}

type ChatMessage struct {
	Role    string      `json:"role"`
	Content interface{} `json:"content"`
	// Tool-calling fields carried through to/from the backend.
	ToolCalls  json.RawMessage `json:"tool_calls,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
	Name       string          `json:"name,omitempty"`
}

type ChatResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Created int64  `json:"created"`
	Choices []struct {
		Index int `json:"index"`
		Delta struct {
			Role      string          `json:"role"`
			Content   string          `json:"content"`
			ToolCalls json.RawMessage `json:"tool_calls"`
		} `json:"delta"`
		Message struct {
			Role      string          `json:"role"`
			Content   string          `json:"content"`
			ToolCalls json.RawMessage `json:"tool_calls"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"usage"`
}

func main() {
	model := flag.String("model", "codefree/GLM-4.7", "Default model (informational)")
	port := flag.String("port", "8016", "Server port")
	apiKey := flag.String("api-key", "kuzwa9-kixpof-pyPrib", "API key for server authentication")
	// Retained for backward-compatible invocation; only server mode is supported.
	_ = flag.String("mode", "server", "Mode (only 'server' is supported)")
	_ = flag.String("prompt", "", "Deprecated: no longer used")
	flag.Parse()
	_ = model

	initLogger()

	creds, err := LoadCredentials()
	if err != nil {
		logError("Failed to load credentials: %v", err)
		os.Exit(1)
	}

	client := CreateClientFromCreds(creds)
	server := NewCodeFreeServer(client, *port, *apiKey)
	server.Start()
}
