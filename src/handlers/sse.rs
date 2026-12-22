//! The upstream sends one JSON value per SSE data line. HTTP chunks can end
//! anywhere, including in the middle of a UTF-8 character or a JSON escape.

use std::io;

use salvo::hyper::body::Bytes;
use serde_json::Value;
use tokio_stream::{Stream, StreamExt};

/// Keep line endings for the chat proxy. Borrow whole lines from the HTTP
/// chunk and copy only a line that spans chunks.
pub(crate) fn lines(
    mut chunks: impl Stream<Item = reqwest::Result<Bytes>> + Unpin,
) -> impl Stream<Item = io::Result<Bytes>> {
    async_stream::try_stream! {
        let mut pending = Vec::new();
        while let Some(chunk) = chunks.next().await {
            let mut bytes = chunk.map_err(io::Error::other)?;
            while let Some(end) = bytes.iter().position(|&b| b == b'\n') {
                let line = bytes.split_to(end + 1);
                if pending.is_empty() {
                    yield line;
                } else {
                    pending.extend_from_slice(&line);
                    yield Bytes::from(std::mem::take(&mut pending));
                }
            }
            pending.extend_from_slice(&bytes);
        }
        if !pending.is_empty() {
            yield Bytes::from(pending);
        }
    }
}

pub(crate) fn events(
    chunks: impl Stream<Item = reqwest::Result<Bytes>> + Unpin,
) -> impl Stream<Item = io::Result<Value>> {
    async_stream::try_stream! {
        let lines = lines(chunks);
        tokio::pin!(lines);
        while let Some(line) = lines.next().await {
            let line = line?;
            let Some(data) = line.strip_prefix(b"data:") else {
                continue;
            };
            let data = data.trim_ascii();
            if !data.is_empty() && data != b"[DONE]" {
                yield serde_json::from_slice::<Value>(data)?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn json_survives_every_byte_boundary() {
        let args = json!({"content": "经营现金流，\n利率 3% 📈 𠀀\u{fffd}"}).to_string();
        let delta = json!({"type":"response.function_call_arguments.delta","delta":args});
        let done = json!({"type":"response.completed","response":{"output":[{"arguments":args}]}});
        let wire = Bytes::from(format!(
            ": ping\r\nevent: response\r\ndata: {delta}\r\n\r\ndata:{done}\n\ndata: [DONE]\n\n"
        ));
        for cut in 0..=wire.len() {
            let input = tokio_stream::iter([Ok(wire.slice(..cut)), Ok(wire.slice(cut..))]);
            let events = events(input);
            tokio::pin!(events);
            assert_eq!(events.next().await.unwrap().unwrap(), delta, "cut {cut}");
            assert_eq!(events.next().await.unwrap().unwrap(), done, "cut {cut}");
            assert!(events.next().await.is_none());
        }
    }

    #[tokio::test]
    async fn long_line_and_unterminated_tail_are_lossless() {
        let text = "股价与分红".repeat(4096);
        let wire = format!("data: {{\"text\":\"{text}\"}}\n\ndata: {{\"done\":true}}");
        let chunks = wire
            .as_bytes()
            .chunks(7)
            .map(|s| Ok(Bytes::copy_from_slice(s)));
        let events = events(tokio_stream::iter(chunks));
        tokio::pin!(events);
        assert_eq!(events.next().await.unwrap().unwrap()["text"], text);
        assert_eq!(events.next().await.unwrap().unwrap()["done"], true);
        assert!(events.next().await.is_none());
    }

    #[tokio::test]
    async fn invalid_or_truncated_data_is_an_error() {
        for wire in [
            b"data: {\"content\":\"\xff\"}\n".as_slice(),
            b"data: {\"content\":\"\xe7\x8e",
        ] {
            let events = events(tokio_stream::iter([Ok(Bytes::from_static(wire))]));
            tokio::pin!(events);
            assert!(events.next().await.unwrap().is_err());
            assert!(events.next().await.is_none());
        }
    }
}
