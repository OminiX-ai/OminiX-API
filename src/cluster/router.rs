//! Prefix-affinity + least-loaded replica selection and prefix-key extraction (ADR 0005 Phase 2).

use serde_json::Value;

/// Lightweight routing view of a ready model replica.
#[derive(Debug, Clone)]
pub struct ReplicaRouteView {
    pub replica_id: String,
    #[allow(dead_code)]
    pub node_id: String,
    pub active_slots: usize,
    pub max_slots: usize,
    /// Non-zero when this replica is verified via live `/v1/oasp/kv/directory`
    /// telemetry to hold warm KV state matching this request's prefix (higher = better).
    pub kv_warm_score: u64,
}

/// Result of replica selection for an incoming request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaSelection {
    pub index: usize,
    pub replica_id: String,
    pub affinity_hit: bool,
}

/// Deterministic FNV-1a 64-bit hash for prefix keys.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// SplitMix64 avalanche mixer for uniform Rendezvous / HRW consistent hashing.
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Rendezvous (HRW) score for `(prefix_hash, replica_id)`.
fn hrw_score(prefix_hash: u64, replica_id: &str) -> u64 {
    let r_hash = fnv1a_64(replica_id.as_bytes());
    mix64(prefix_hash ^ r_hash.rotate_left(17))
}

/// Maximum load skew above the least-loaded replica before prefix affinity overflows.
const MAX_AFFINITY_LOAD_SKEW: usize = 2;

/// Select a ready replica using:
/// 1. Explicit `preferred_replica_id` (e.g., OASP `ctx_id` owner replica): strictly honored
///    regardless of load skew when `strict_preferred` is true (required for stateful
///    `previous_response_id` continuations), otherwise honored if within load headroom,
/// 2. Live `/v1/oasp/kv/directory`-verified warm KV replica if within load headroom,
/// 3. Rendezvous (HRW) sticky prefix affinity from `prefix_key` if within load headroom,
/// 4. Least-loaded overflow replica (`min(load_ratio, active_slots, replica_id)`).
pub fn select_replica(
    candidates: &[ReplicaRouteView],
    prefix_key: Option<&str>,
    preferred_replica_id: Option<&str>,
) -> Option<ReplicaSelection> {
    select_replica_with_pin(candidates, prefix_key, preferred_replica_id, false)
}

pub fn select_replica_with_pin(
    candidates: &[ReplicaRouteView],
    prefix_key: Option<&str>,
    preferred_replica_id: Option<&str>,
    strict_preferred: bool,
) -> Option<ReplicaSelection> {
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        let affinity_hit = preferred_replica_id
            .is_some_and(|p| p == candidates[0].replica_id)
            || prefix_key.is_some_and(|k| !k.is_empty());
        return Some(ReplicaSelection {
            index: 0,
            replica_id: candidates[0].replica_id.clone(),
            affinity_hit,
        });
    }

    let min_active = candidates
        .iter()
        .map(|c| c.active_slots)
        .min()
        .unwrap_or(0);

    let within_headroom = |c: &ReplicaRouteView| {
        let cap = c.max_slots.max(1);
        c.active_slots < cap && c.active_slots <= min_active.saturating_add(MAX_AFFINITY_LOAD_SKEW)
    };

    // 1. Explicit sticky replica (e.g., OASP context owner carrying stateful `previous_response_id`)
    if let Some(pref) = preferred_replica_id.filter(|s| !s.is_empty()) {
        if let Some((idx, c)) = candidates
            .iter()
            .enumerate()
            .find(|(_, c)| c.replica_id == pref)
        {
            if strict_preferred || within_headroom(c) {
                return Some(ReplicaSelection {
                    index: idx,
                    replica_id: c.replica_id.clone(),
                    affinity_hit: true,
                });
            }
        }
    }

    // 2. Live `/v1/oasp/kv/directory`-verified warm KV replica (beats blind HRW hashing
    //    when an overflowed turn warmed a peer replica or another replica rebooted).
    if let Some((idx, c)) = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.kv_warm_score > 0 && within_headroom(c))
        .max_by(|(_, a), (_, b)| {
            a.kv_warm_score
                .cmp(&b.kv_warm_score)
                .then_with(|| b.active_slots.cmp(&a.active_slots))
        })
    {
        return Some(ReplicaSelection {
            index: idx,
            replica_id: c.replica_id.clone(),
            affinity_hit: true,
        });
    }

    // 3. Prefix-hash Rendezvous (HRW) sticky affinity
    if let Some(key) = prefix_key.filter(|s| !s.is_empty()) {
        let p_hash = fnv1a_64(key.as_bytes());
        if let Some((idx, c)) = candidates
            .iter()
            .enumerate()
            .max_by_key(|(_, c)| hrw_score(p_hash, &c.replica_id))
        {
            if within_headroom(c) {
                return Some(ReplicaSelection {
                    index: idx,
                    replica_id: c.replica_id.clone(),
                    affinity_hit: true,
                });
            }
        }
    }

    // 3. Least-loaded overflow replica
    let (best_idx, best) = candidates
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let ratio_a = (a.active_slots as f64) / (a.max_slots.max(1) as f64);
            let ratio_b = (b.active_slots as f64) / (b.max_slots.max(1) as f64);
            ratio_a
                .partial_cmp(&ratio_b)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.active_slots.cmp(&b.active_slots))
                .then_with(|| a.replica_id.cmp(&b.replica_id))
        })?;

    Some(ReplicaSelection {
        index: best_idx,
        replica_id: best.replica_id.clone(),
        affinity_hit: false,
    })
}

fn push_truncated(buf: &mut String, s: &str, max_bytes: usize) {
    if buf.len() >= max_bytes {
        return;
    }
    let remaining = max_bytes - buf.len();
    if s.len() <= remaining {
        buf.push_str(s);
    } else {
        let mut end = remaining;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        buf.push_str(&s[..end]);
    }
}

fn value_text_preview(v: &Value, buf: &mut String, max_bytes: usize) {
    match v {
        Value::String(s) => push_truncated(buf, s, max_bytes),
        Value::Array(arr) => {
            for item in arr {
                if buf.len() >= max_bytes {
                    break;
                }
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    push_truncated(buf, t, max_bytes);
                } else if let Some(s) = item.as_str() {
                    push_truncated(buf, s, max_bytes);
                }
            }
        }
        _ => {}
    }
}

/// Extract a stable multi-turn prefix key from an OpenAI `/v1/chat/completions` JSON body.
///
/// Uses explicit `x_ominix_cache.prefix_key` / `session_id` if present, otherwise hashes
/// the system prompt(s) plus the first user message so follow-up turns stick to the same replica.
pub fn extract_prefix_key_from_chat(body: &Value) -> Option<String> {
    if let Some(k) = body
        .pointer("/x_ominix_cache/prefix_key")
        .or_else(|| body.get("session_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Some(k.to_string());
    }

    let messages = body.get("messages")?.as_array()?;
    let mut prefix = String::new();
    const MAX_PREFIX_BYTES: usize = 2048;
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            push_truncated(&mut prefix, role, MAX_PREFIX_BYTES);
            push_truncated(&mut prefix, ":", MAX_PREFIX_BYTES);
            if let Some(c) = msg.get("content") {
                value_text_preview(c, &mut prefix, MAX_PREFIX_BYTES);
            }
            push_truncated(&mut prefix, "\n", MAX_PREFIX_BYTES);
        } else if role == "user" {
            push_truncated(&mut prefix, "user:", MAX_PREFIX_BYTES);
            if let Some(c) = msg.get("content") {
                value_text_preview(c, &mut prefix, MAX_PREFIX_BYTES);
            }
            break;
        }
    }
    if prefix.is_empty() {
        None
    } else {
        Some(prefix)
    }
}

/// Extract a stable prefix key from an OpenAI `/v1/responses` JSON body.
pub fn extract_prefix_key_from_responses(body: &Value) -> Option<String> {
    if let Some(k) = body
        .pointer("/x_ominix_cache/prefix_key")
        .or_else(|| body.get("previous_response_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return Some(k.to_string());
    }

    let mut prefix = String::new();
    const MAX_PREFIX_BYTES: usize = 2048;
    if let Some(inst) = body.get("instructions").and_then(Value::as_str) {
        push_truncated(&mut prefix, "inst:", MAX_PREFIX_BYTES);
        push_truncated(&mut prefix, inst, MAX_PREFIX_BYTES);
        push_truncated(&mut prefix, "\n", MAX_PREFIX_BYTES);
    }
    if let Some(input) = body.get("input") {
        match input {
            Value::String(s) => push_truncated(&mut prefix, s, MAX_PREFIX_BYTES),
            Value::Array(arr) => {
                if let Some(first) = arr.first() {
                    if let Some(c) = first.get("content") {
                        value_text_preview(c, &mut prefix, MAX_PREFIX_BYTES);
                    } else if let Some(t) = first.get("text").and_then(Value::as_str) {
                        push_truncated(&mut prefix, t, MAX_PREFIX_BYTES);
                    }
                }
            }
            _ => {}
        }
    }
    if prefix.is_empty() {
        None
    } else {
        Some(prefix)
    }
}

/// Extract a stable prefix key from an OASP `task.submit` / `ctx.fork` params object.
pub fn extract_prefix_key_from_oasp(params: &Value, ctx_id: Option<&str>) -> Option<String> {
    if let Some(cid) = ctx_id.filter(|s| !s.is_empty()) {
        return Some(cid.to_string());
    }
    extract_prefix_key_from_responses(params).or_else(|| {
        params
            .get("delta")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(|s| s.chars().take(512).collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sticky_prefix_affinity_and_least_loaded_overflow() {
        let replicas = vec![
            ReplicaRouteView {
                replica_id: "qwen4-ms004-1".into(),
                node_id: "ms004".into(),
                active_slots: 0,
                max_slots: 4,
                kv_warm_score: 0,
            },
            ReplicaRouteView {
                replica_id: "qwen4-ms003-2".into(),
                node_id: "ms003".into(),
                active_slots: 0,
                max_slots: 4,
                kv_warm_score: 0,
            },
        ];

        // Same prefix key always routes deterministically to the same sticky replica.
        let sel1 = select_replica(&replicas, Some("system:You are a coder.\nuser:Fix bug"), None).unwrap();
        let sel2 = select_replica(&replicas, Some("system:You are a coder.\nuser:Fix bug"), None).unwrap();
        assert_eq!(sel1.replica_id, sel2.replica_id);
        assert!(sel1.affinity_hit);

        // Live /v1/oasp/kv/directory warm match overrides blind HRW hashing when within load headroom.
        let mut dir_warm = replicas.clone();
        let other_idx = 1 - sel1.index;
        dir_warm[other_idx].kv_warm_score = 4096;
        let sel_dir = select_replica(&dir_warm, Some("system:You are a coder.\nuser:Fix bug"), None).unwrap();
        assert_eq!(sel_dir.replica_id, dir_warm[other_idx].replica_id);
        assert!(sel_dir.affinity_hit);

        // When the sticky replica is heavily loaded, routing overflows to the least-loaded replica.
        let mut skewed = replicas.clone();
        skewed[sel1.index].active_slots = 4;
        let overflow = select_replica(&skewed, Some("system:You are a coder.\nuser:Fix bug"), None).unwrap();
        assert_ne!(overflow.replica_id, sel1.replica_id);
        assert!(!overflow.affinity_hit);

        // Stateful OASP `previous_response_id` strict pin NEVER overflows onto another replica.
        let strict = select_replica_with_pin(
            &skewed,
            Some("system:You are a coder.\nuser:Fix bug"),
            Some(&sel1.replica_id),
            true,
        )
        .unwrap();
        assert_eq!(strict.replica_id, sel1.replica_id);
        assert!(strict.affinity_hit);
    }

    #[test]
    fn extracts_stable_prefix_key_across_multi_turn_chat() {
        let turn1 = json!({
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Refactor src/main.rs"}
            ]
        });
        let turn2 = json!({
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Refactor src/main.rs"},
                {"role": "assistant", "content": "Sure, here is the plan."},
                {"role": "user", "content": "Now implement step 2."}
            ]
        });
        assert_eq!(
            extract_prefix_key_from_chat(&turn1),
            extract_prefix_key_from_chat(&turn2)
        );
    }
}
