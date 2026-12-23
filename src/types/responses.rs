//! Stateful OpenAI Responses API & ADR 0002 (`ominix-inference/v1`) data structures,
//! input/tool normalization, and cluster-scoped `ResponseStore`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{
    ChatCompletionResponse, ChatMessage, ContentPart, FunctionCall, ImageUrl, MessageContent, Tool,
    ToolCall, ToolFunction,
};

pub const MAX_RESPONSES: usize = 8_192;
pub const MAX_PIN_TTL_MS: u64 = 600_000;

static NEXT_RESP_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn next_response_id() -> String {
    format!("resp_{}", NEXT_RESP_SEQ.fetch_add(1, Ordering::Relaxed))
}

pub fn next_call_seq() -> u64 {
    NEXT_RESP_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// A stored conversation checkpoint keyed by `response_id`, decoupled from any
/// single HTTP request or WebSocket connection lifetime (ADR 0002 Decision 2).
#[derive(Clone, Debug)]
pub struct ResponseAnchor {
    pub id: String,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<Tool>>,
    pub temperature: Option<f32>,
    pub estimated_tokens: u32,
    pub last_used: u64,
    pub pinned_until: Option<Instant>,
}

/// Bounded LRU store for `previous_response_id` continuation and zero-copy forking.
#[derive(Default)]
pub struct ResponseStore {
    clock: u64,
    anchors: HashMap<String, ResponseAnchor>,
}

impl ResponseStore {
    pub fn len(&self) -> usize {
        self.anchors.len()
    }

    pub fn get(&mut self, id: &str) -> Option<ResponseAnchor> {
        self.clock += 1;
        let used = self.clock;
        let anchor = self.anchors.get_mut(id)?;
        anchor.last_used = used;
        Some(anchor.clone())
    }

    pub fn insert(&mut self, mut anchor: ResponseAnchor) {
        self.clock += 1;
        anchor.last_used = self.clock;
        let now = Instant::now();
        if self.anchors.len() >= MAX_RESPONSES && !self.anchors.contains_key(&anchor.id) {
            // Prefer evicting the oldest unpinned entry; fall back to oldest overall if all pinned.
            let candidate = self
                .anchors
                .iter()
                .filter(|(_, a)| a.pinned_until.is_none_or(|until| until <= now))
                .min_by_key(|(_, a)| a.last_used)
                .or_else(|| self.anchors.iter().min_by_key(|(_, a)| a.last_used))
                .map(|(k, _)| k.clone());
            if let Some(evict_id) = candidate {
                self.anchors.remove(&evict_id);
            }
        }
        self.anchors.insert(anchor.id.clone(), anchor);
    }

    pub fn remove(&mut self, id: &str) -> bool {
        self.anchors.remove(id).is_some()
    }

    pub fn pin(&mut self, id: &str, ttl_ms: u64) -> bool {
        let Some(anchor) = self.anchors.get_mut(id) else {
            return false;
        };
        let bounded = ttl_ms.min(MAX_PIN_TTL_MS);
        anchor.pinned_until = Some(Instant::now() + Duration::from_millis(bounded));
        true
    }

    pub fn unpin(&mut self, id: &str) -> bool {
        let Some(anchor) = self.anchors.get_mut(id) else {
            return false;
        };
        anchor.pinned_until = None;
        true
    }
}

fn extract_message_content(v: Option<&Value>) -> Option<MessageContent> {
    match v {
        Some(Value::String(s)) => Some(MessageContent::Text(s.clone())),
        Some(Value::Array(parts)) => {
            let has_image = parts.iter().any(|p| {
                matches!(
                    p.get("type").and_then(Value::as_str),
                    Some("input_image" | "image_url")
                )
            });
            if has_image {
                let converted: Vec<ContentPart> = parts
                    .iter()
                    .filter_map(|p| {
                        let ptype = p.get("type").and_then(Value::as_str).unwrap_or("text");
                        match ptype {
                            "input_image" | "image_url" => {
                                let url = p
                                    .get("image_url")
                                    .and_then(|u| {
                                        u.as_str()
                                            .or_else(|| u.get("url").and_then(Value::as_str))
                                    })?
                                    .to_string();
                                Some(ContentPart {
                                    part_type: "image_url".to_string(),
                                    text: None,
                                    image_url: Some(ImageUrl { url }),
                                })
                            }
                            _ => p.get("text").and_then(Value::as_str).map(|t| ContentPart {
                                part_type: "text".to_string(),
                                text: Some(t.to_string()),
                                image_url: None,
                            }),
                        }
                    })
                    .collect();
                Some(MessageContent::Parts(converted))
            } else {
                let text = parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str).or_else(|| p.as_str()))
                    .collect::<Vec<_>>()
                    .join("");
                Some(MessageContent::Text(text))
            }
        }
        _ => None,
    }
}

/// Normalize OpenAI Responses `input` (string or typed items array) plus optional
/// `instructions` into `OminiX-API` `ChatMessage` entries.
pub fn responses_input_to_messages(
    input: Option<&Value>,
    instructions: Option<&str>,
) -> Result<Vec<ChatMessage>, String> {
    let mut out: Vec<ChatMessage> = Vec::new();
    if let Some(inst) = instructions.filter(|s| !s.is_empty()) {
        out.push(ChatMessage {
            role: "system".to_string(),
            content: Some(MessageContent::Text(inst.to_string())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        });
    }

    let Some(input) = input else {
        return Ok(out);
    };

    match input {
        Value::String(s) => out.push(ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text(s.clone())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }),
        Value::Array(items) => {
            let mut pending_reasoning: Option<String> = None;
            for item in items {
                if let Some(s) = item.as_str() {
                    pending_reasoning = None;
                    out.push(ChatMessage {
                        role: "user".to_string(),
                        content: Some(MessageContent::Text(s.to_string())),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                    continue;
                }
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                match item_type {
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("call_0")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => "{}".to_string(),
                        };
                        let tc = ToolCall {
                            id: call_id,
                            call_type: "function".to_string(),
                            function: FunctionCall { name, arguments },
                        };
                        if out.last().is_some_and(|m| m.role == "assistant") {
                            let last = out.last_mut().unwrap();
                            if last.reasoning_content.is_none() {
                                last.reasoning_content = pending_reasoning.take();
                            }
                            last.tool_calls.get_or_insert_with(Vec::new).push(tc);
                        } else {
                            out.push(ChatMessage {
                                role: "assistant".to_string(),
                                content: None,
                                reasoning_content: pending_reasoning.take(),
                                tool_calls: Some(vec![tc]),
                                tool_call_id: None,
                            });
                        }
                    }
                    "function_call_output" => {
                        pending_reasoning = None;
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("call_0")
                            .to_string();
                        let output_text = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => String::new(),
                        };
                        out.push(ChatMessage {
                            role: "tool".to_string(),
                            content: Some(MessageContent::Text(output_text)),
                            reasoning_content: None,
                            tool_calls: None,
                            tool_call_id: Some(call_id),
                        });
                    }
                    "reasoning" => {
                        let r_text = extract_message_content(item.get("content"))
                            .and_then(|mc| match mc {
                                MessageContent::Text(s) if !s.is_empty() => Some(s),
                                _ => None,
                            })
                            .or_else(|| {
                                item.get("text")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                    .map(str::to_string)
                            });
                        if let Some(txt) = r_text {
                            match pending_reasoning.as_mut() {
                                Some(acc) => acc.push_str(&txt),
                                None => pending_reasoning = Some(txt),
                            }
                        }
                    }
                    _ => {
                        let raw_role = item
                            .get("role")
                            .and_then(Value::as_str)
                            .ok_or_else(|| format!("Responses input item missing role/type: {item}"))?;
                        let role = if raw_role == "developer" {
                            "system".to_string()
                        } else {
                            raw_role.to_string()
                        };
                        let content = extract_message_content(item.get("content"));
                        let explicit_reasoning = item
                            .get("reasoning_content")
                            .or_else(|| item.get("reasoning"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string);
                        let reasoning_content = if role == "assistant" {
                            explicit_reasoning.or_else(|| pending_reasoning.take())
                        } else {
                            pending_reasoning = None;
                            None
                        };
                        let tool_calls = item
                            .get("tool_calls")
                            .and_then(|v| serde_json::from_value::<Vec<ToolCall>>(v.clone()).ok());
                        let tool_call_id = item
                            .get("tool_call_id")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        out.push(ChatMessage {
                            role,
                            content,
                            reasoning_content,
                            tool_calls,
                            tool_call_id,
                        });
                    }
                }
            }
        }
        _ => return Err("input must be a string or an array of items".to_string()),
    }

    Ok(out)
}

/// Convert OpenAI Responses flat tool definitions (`{type, name, description, parameters}`)
/// or Chat Completions nested tool definitions (`{type, function: {...}}`) into `Vec<Tool>`.
pub fn responses_tools_to_chat(tools: Option<&Value>) -> Option<Vec<Tool>> {
    let arr = tools?.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let converted: Vec<Tool> = arr
        .iter()
        .filter_map(|t| {
            let tool_type = t
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("function")
                .to_string();
            if let Some(func) = t.get("function") {
                Some(Tool {
                    tool_type,
                    function: ToolFunction {
                        name: func.get("name")?.as_str()?.to_string(),
                        description: func
                            .get("description")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        parameters: func.get("parameters").cloned(),
                    },
                })
            } else {
                Some(Tool {
                    tool_type,
                    function: ToolFunction {
                        name: t.get("name")?.as_str()?.to_string(),
                        description: t
                            .get("description")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        parameters: t.get("parameters").cloned(),
                    },
                })
            }
        })
        .collect();
    if converted.is_empty() {
        None
    } else {
        Some(converted)
    }
}

/// Select the deepest offered `x_ominix_cache.semantic_boundaries` checkpoint
/// covered by `cached_tokens` (ADR 0002 Extension A / Octos `SemanticCheckpointReport`).
pub fn select_semantic_checkpoint(
    body: &Value,
    input_tokens: u32,
    cached_tokens: u32,
) -> Option<Value> {
    let boundaries = body
        .pointer("/x_ominix_cache/semantic_boundaries")
        .and_then(Value::as_array)?;
    let restored_id = if cached_tokens > 0 {
        boundaries
            .iter()
            .filter_map(|b| {
                let id = b.get("boundary_id").and_then(Value::as_str)?;
                let est = b.get("prefix_token_estimate").and_then(Value::as_u64)? as u32;
                (est <= cached_tokens).then_some((est, id))
            })
            .max_by_key(|(est, _)| *est)
            .map(|(_, id)| id.to_string())
    } else {
        None
    };
    Some(json!({
        "restored_boundary_id": restored_id,
        "restored_prefix_tokens": cached_tokens,
        "re_prefill_tokens": input_tokens.saturating_sub(cached_tokens),
    }))
}

/// Convert a `ChatCompletionResponse` into Responses API `output` items,
/// emitted tool-call tuples `(item_id, call_id, name, arguments)`, and the
/// assistant `ChatMessage` to append to the stored `ResponseAnchor`.
pub fn chat_response_to_responses_output(
    resp: &ChatCompletionResponse,
    resp_id: &str,
) -> (
    Vec<Value>,
    Option<ChatMessage>,
    Vec<(String, String, String, String)>,
    &'static str,
) {
    let mut output: Vec<Value> = Vec::new();
    let mut emitted_calls: Vec<(String, String, String, String)> = Vec::new();
    let Some(choice) = resp.choices.first() else {
        return (output, None, emitted_calls, "completed");
    };

    let status = if choice.finish_reason == "length" {
        "incomplete"
    } else {
        "completed"
    };

    let text = choice
        .message
        .content
        .as_ref()
        .map(|c| c.as_text().to_string())
        .unwrap_or_default();

    if !text.is_empty() {
        output.push(json!({
            "type": "message",
            "id": format!("msg_{resp_id}"),
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text}],
        }));
    }

    if let Some(tcs) = &choice.message.tool_calls {
        for (idx, tc) in tcs.iter().enumerate() {
            let seq = next_call_seq();
            let item_id = format!("fc_{seq}_{idx}");
            let call_id = if tc.id.is_empty() {
                format!("call_{seq}_{idx}")
            } else {
                tc.id.clone()
            };
            output.push(json!({
                "type": "function_call",
                "id": item_id,
                "call_id": call_id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
                "status": "completed",
            }));
            emitted_calls.push((
                item_id,
                call_id,
                tc.function.name.clone(),
                tc.function.arguments.clone(),
            ));
        }
    }

    let assistant_msg = if !text.is_empty() || choice.message.tool_calls.is_some() {
        Some(choice.message.clone())
    } else {
        None
    };

    (output, assistant_msg, emitted_calls, status)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_store_tracks_lru_pin_and_delete() {
        let mut store = ResponseStore::default();
        store.insert(ResponseAnchor {
            id: "resp_1".into(),
            model: "qwen3".into(),
            messages: vec![],
            tools: None,
            temperature: None,
            estimated_tokens: 120,
            last_used: 0,
            pinned_until: None,
        });
        assert_eq!(store.len(), 1);
        assert!(store.pin("resp_1", 60_000));
        assert!(store.get("resp_1").unwrap().pinned_until.is_some());
        assert!(store.unpin("resp_1"));
        assert!(store.get("resp_1").unwrap().pinned_until.is_none());
        assert!(store.remove("resp_1"));
        assert!(store.get("resp_1").is_none());
    }

    #[test]
    fn responses_input_and_tools_normalize_cleanly() {
        let input = json!([
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "input_text", "text": "Check weather"}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "weather", "arguments": "{\"city\":\"SF\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "Sunny 19C"}
        ]);
        let msgs = responses_input_to_messages(Some(&input), None).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].tool_calls.as_ref().unwrap()[0].id, "call_1");
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));

        let tools = json!([{
            "type": "function",
            "name": "weather",
            "description": "Get weather",
            "parameters": {"type": "object"}
        }]);
        let parsed_tools = responses_tools_to_chat(Some(&tools)).unwrap();
        assert_eq!(parsed_tools.len(), 1);
        assert_eq!(parsed_tools[0].function.name, "weather");

        let body = json!({
            "x_ominix_cache": {
                "semantic_boundaries": [
                    {"boundary_id": "b_sys", "prefix_token_estimate": 400},
                    {"boundary_id": "b_deck", "prefix_token_estimate": 4000}
                ]
            }
        });
        let cp = select_semantic_checkpoint(&body, 5000, 4200).unwrap();
        assert_eq!(cp["restored_boundary_id"], json!("b_deck"));
        assert_eq!(cp["re_prefill_tokens"], json!(800));
    }

    #[test]
    fn responses_input_preserves_reasoning_items_on_assistant_messages() {
        let input = json!([
            {"role": "user", "content": "Inspect disk"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Need to run df -h."}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "bash", "arguments": "{\"cmd\":\"df -h\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "50%"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Half full."}]},
            {"role": "assistant", "content": "Disk is 50% used."}
        ]);
        let msgs = responses_input_to_messages(Some(&input), None).unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].reasoning_content.as_deref(), Some("Need to run df -h."));
        assert_eq!(msgs[1].tool_calls.as_ref().unwrap().len(), 1);
        assert_eq!(msgs[2].role, "tool");
        assert_eq!(msgs[2].reasoning_content, None);
        assert_eq!(msgs[3].role, "assistant");
        assert_eq!(msgs[3].reasoning_content.as_deref(), Some("Half full."));
        assert_eq!(
            msgs[3].content.as_ref().map(|c| c.as_text()),
            Some("Disk is 50% used.")
        );
    }
}
