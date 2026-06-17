package main

import (
	"encoding/json"
	"testing"
)

func TestResponsesInputBridge(t *testing.T) {
	input := json.RawMessage(`[
		{"role":"developer","content":[{"type":"input_text","text":"be concise"}]},
		{"role":"user","content":[{"type":"input_text","text":"hello"}]},
		{"type":"reasoning","summary":"hidden"},
		{"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{\"q\":\"x\"}"},
		{"type":"function_call_output","call_id":"call_1","output":"ok"}
	]`)

	messages := convertResponsesInput(input, "system root")
	if len(messages) != 5 {
		t.Fatalf("expected 5 bridged messages, got %d: %#v", len(messages), messages)
	}
	if messages[0].Role != "system" || messages[1].Role != "system" || messages[2].Role != "user" {
		t.Fatalf("unexpected roles: %#v", messages)
	}
	if !hasToolCalls(messages[3].ToolCalls) {
		t.Fatalf("function_call was not bridged to tool_calls")
	}
	if messages[4].Role != "tool" || messages[4].ToolCallID != "call_1" {
		t.Fatalf("function_call_output was not bridged to tool message: %#v", messages[4])
	}
}

func TestResponsesToolsBridgeFiltersBuiltins(t *testing.T) {
	tools, allowed := convertResponsesTools(json.RawMessage(`[
		{"type":"web_search_preview"},
		{"type":"function","name":"run","description":"Run","parameters":{"type":"object"}}
	]`))
	if jsonArrayLen(tools) != 1 {
		t.Fatalf("expected only one function tool, got %s", string(tools))
	}
	if !allowed["run"] {
		t.Fatalf("expected run to be allowed")
	}
	choice := convertResponsesToolChoice(json.RawMessage(`{"type":"function","name":"web_search_preview"}`), allowed)
	if string(choice) != `"auto"` {
		t.Fatalf("expected filtered tool_choice to downgrade to auto, got %s", string(choice))
	}
}

func TestBuildResponsesOutputForToolCalls(t *testing.T) {
	raw := json.RawMessage(`[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]`)
	items := buildResponsesOutputItems("", raw)
	if len(items) != 1 {
		t.Fatalf("expected one function_call output item, got %#v", items)
	}
	item, ok := items[0].(map[string]interface{})
	if !ok || item["type"] != "function_call" || item["name"] != "lookup" {
		t.Fatalf("unexpected function_call item: %#v", items[0])
	}
}

func TestSanitizeMessagesForNoTools(t *testing.T) {
	raw := json.RawMessage(`[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]`)
	messages := sanitizeMessagesForNoTools([]ChatMessage{
		{Role: "assistant", ToolCalls: raw},
		{Role: "tool", ToolCallID: "call_1", Content: "result"},
	})
	if len(messages) != 2 {
		t.Fatalf("expected two sanitized messages, got %#v", messages)
	}
	for _, msg := range messages {
		if msg.Role == "tool" || hasToolCalls(msg.ToolCalls) || msg.ToolCallID != "" {
			t.Fatalf("tool-specific fields were not stripped: %#v", msg)
		}
	}
}

func TestHasImageParts(t *testing.T) {
	if hasImageParts("plain text") {
		t.Fatal("string should not have image parts")
	}
	if hasImageParts(nil) {
		t.Fatal("nil should not have image parts")
	}
	if hasImageParts([]interface{}{
		map[string]interface{}{"type": "text", "text": "hello"},
	}) {
		t.Fatal("text-only array should not have image parts")
	}
	if !hasImageParts([]interface{}{
		map[string]interface{}{"type": "text", "text": "describe"},
		map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/jpeg;base64,abc"}},
	}) {
		t.Fatal("image_url content should have image parts")
	}
	if !hasImageParts([]interface{}{
		map[string]interface{}{"type": "input_image", "image_url": "data:image/png;base64,xyz"},
	}) {
		t.Fatal("input_image content should have image parts")
	}
}


func TestConvertResponsesImageParts(t *testing.T) {
	// input_image → image_url with url object
	parts := []interface{}{
		map[string]interface{}{"type": "input_text", "text": "describe this"},
		map[string]interface{}{"type": "input_image", "image_url": "https://example.com/img.jpg"},
	}
	result := convertResponsesImageParts(parts)
	if len(result) != 2 {
		t.Fatalf("expected 2 parts, got %d", len(result))
	}
	// Check input_text → text
	m0, ok := result[0].(map[string]interface{})
	if !ok {
		t.Fatal("part 0 should be map")
	}
	if m0["type"] != "text" {
		t.Fatalf("expected type=text, got %v", m0["type"])
	}
	if m0["text"] != "describe this" {
		t.Fatalf("expected text, got %v", m0["text"])
	}
	// Check input_image → image_url
	m1, ok := result[1].(map[string]interface{})
	if !ok {
		t.Fatal("part 1 should be map")
	}
	if m1["type"] != "image_url" {
		t.Fatalf("expected type=image_url, got %v", m1["type"])
	}
	imgObj, ok := m1["image_url"].(map[string]interface{})
	if !ok {
		t.Fatalf("image_url should be object, got %T", m1["image_url"])
	}
	if imgObj["url"] != "https://example.com/img.jpg" {
		t.Fatalf("expected url, got %v", imgObj["url"])
	}
}

func TestConvertResponsesImagePartsWithDetail(t *testing.T) {
	parts := []interface{}{
		map[string]interface{}{"type": "input_image", "image_url": "data:image/png;base64,abc", "detail": "high"},
	}
	result := convertResponsesImageParts(parts)
	if len(result) != 1 {
		t.Fatalf("expected 1 part, got %d", len(result))
	}
	m, ok := result[0].(map[string]interface{})
	if !ok {
		t.Fatal("part should be map")
	}
	if m["type"] != "image_url" {
		t.Fatalf("expected type=image_url, got %v", m["type"])
	}
	imgObj, ok := m["image_url"].(map[string]interface{})
	if !ok {
		t.Fatalf("image_url should be object, got %T", m["image_url"])
	}
	if imgObj["detail"] != "high" {
		t.Fatalf("expected detail=high, got %v", imgObj["detail"])
	}
}

func TestFlattenMessageContentPreservesImages(t *testing.T) {
	imageContent := []interface{}{
		map[string]interface{}{"type": "text", "text": "describe this image"},
		map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/jpeg;base64,abc"}},
	}
	messages := []ChatMessage{
		{Role: "user", Content: "hello"},
		{Role: "user", Content: imageContent},
		{Role: "assistant", Content: "hi there"},
	}
	flattened := flattenMessageContent(messages)
	if len(flattened) != 3 {
		t.Fatalf("expected 3 messages, got %d", len(flattened))
	}
	if _, ok := flattened[0].Content.(string); !ok {
		t.Fatal("text-only message should be flattened to string")
	}
	if _, ok := flattened[1].Content.([]interface{}); !ok {
		t.Fatal("image message should preserve array content")
	}
	if _, ok := flattened[2].Content.(string); !ok {
		t.Fatal("text-only assistant message should be flattened to string")
	}
}

func TestNormalizeResponsesContentPreservesImages(t *testing.T) {
	textOnly := []interface{}{
		map[string]interface{}{"type": "input_text", "text": "hello"},
	}
	result := normalizeResponsesContent(textOnly)
	if _, ok := result.(string); !ok {
		t.Fatal("text-only content should return string")
	}

	withImage := []interface{}{
		map[string]interface{}{"type": "input_text", "text": "describe"},
		map[string]interface{}{"type": "input_image", "image_url": "data:image/png;base64,abc"},
	}
	result = normalizeResponsesContent(withImage)
	arr, ok := result.([]interface{})
	if !ok {
		t.Fatal("content with image should return array")
	}
	if len(arr) != 2 {
		t.Fatalf("expected 2 parts, got %d", len(arr))
	}
	// Verify conversion happened: input_text → text, input_image → image_url
	m0, _ := arr[0].(map[string]interface{})
	if m0["type"] != "text" {
		t.Fatalf("expected type=text, got %v", m0["type"])
	}
	m1, _ := arr[1].(map[string]interface{})
	if m1["type"] != "image_url" {
		t.Fatalf("expected type=image_url, got %v", m1["type"])
	}
	imgObj, ok := m1["image_url"].(map[string]interface{})
	if !ok {
		t.Fatalf("image_url should be object, got %T", m1["image_url"])
	}
	if imgObj["url"] != "data:image/png;base64,abc" {
		t.Fatalf("expected url, got %v", imgObj["url"])
	}
}

func TestResponsesBridgeWithImage(t *testing.T) {
	input := json.RawMessage(`[
		{"role":"user","content":[
			{"type":"input_text","text":"describe this"},
			{"type":"input_image","image_url":"https://example.com/img.jpg"}
		]}
	]`)
	messages := convertResponsesInput(input, "")
	if len(messages) != 1 {
		t.Fatalf("expected 1 message, got %d: %#v", len(messages), messages)
	}
	if messages[0].Role != "user" {
		t.Fatalf("expected user role, got %s", messages[0].Role)
	}
	arr, ok := messages[0].Content.([]interface{})
	if !ok {
		t.Fatalf("expected Content to be array with image, got %T", messages[0].Content)
	}
	if len(arr) != 2 {
		t.Fatalf("expected 2 content parts, got %d", len(arr))
	}
	// Verify conversion: input_image → image_url
	m1, _ := arr[1].(map[string]interface{})
	if m1["type"] != "image_url" {
		t.Fatalf("expected type=image_url, got %v", m1["type"])
	}
	imgObj, ok := m1["image_url"].(map[string]interface{})
	if !ok {
		t.Fatalf("image_url should be object, got %T", m1["image_url"])
	}
	if imgObj["url"] != "https://example.com/img.jpg" {
		t.Fatalf("expected url, got %v", imgObj["url"])
	}
}

func TestDedupPreservesUserImage(t *testing.T) {
	imageContent := []interface{}{
		map[string]interface{}{"type": "input_text", "text": "describe"},
		map[string]interface{}{"type": "input_image", "image_url": "data:image/png;base64,abc"},
	}
	messages := []ChatMessage{
		{Role: "system", Content: "You are helpful"},
		{Role: "user", Content: imageContent},
	}
	result := deduplicateResponsesMessages(messages)
	if len(result) != 2 {
		t.Fatalf("expected 2 messages, got %d: %#v", len(result), messages)
	}
	userMsg := result[1]
	if _, ok := userMsg.Content.([]interface{}); !ok {
		t.Fatal("user image content should be preserved as array after dedup")
	}
}

func TestOpenAIChatCompletionsWithImage(t *testing.T) {
	imageContent := []interface{}{
		map[string]interface{}{"type": "text", "text": "describe this"},
		map[string]interface{}{"type": "image_url", "image_url": map[string]interface{}{"url": "data:image/jpeg;base64,ABC123"}},
	}
	messages := []OpenAIMessage{
		{Role: "user", Content: imageContent},
	}
	converted := convertOpenAIMessages(messages)
	if len(converted) != 1 {
		t.Fatalf("expected 1 message, got %d", len(converted))
	}
	arr, ok := converted[0].Content.([]interface{})
	if !ok {
		t.Fatalf("expected Content to be array, got %T", converted[0].Content)
	}
	if len(arr) != 2 {
		t.Fatalf("expected 2 content parts, got %d", len(arr))
	}

	req := OpenAIChatRequest{Model: "gpt-4o", Messages: messages}
	internal := buildInternalFromChat(req)
	if internal.SourceAPI != sourceChatCompletions {
		t.Fatalf("expected source=%s, got %s", sourceChatCompletions, internal.SourceAPI)
	}
	flattened := flattenMessageContent(internal.Messages)
	if len(flattened) != 1 {
		t.Fatalf("expected 1 message, got %d", len(flattened))
	}
	if _, ok := flattened[0].Content.([]interface{}); !ok {
		t.Fatal("image content should survive flattenMessageContent")
	}
}
