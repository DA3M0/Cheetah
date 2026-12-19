//! JSON-constrained decoding (L5 v1, issue #8): a partial-JSON state
//! machine over the generated text, masking tokens that would break the
//! grammar BEFORE sampling. Backend-agnostic — the mask runs on the host
//! logits (native and Vulkan share the sample path, so one implementation
//! covers both).
//!
//! v1 covers the JSON subset agents need: objects, arrays, strings (with
//! escapes), numbers (the strict RFC 8259 rules: no leading zeros, no
//! trailing dot, exponents require digits), booleans, null, and
//! whitespace between tokens. Full GBNF rides a later version.
//!
//! The state machine is EXPLICIT about the object key/value alternation —
//! a string inside an object is a key when opened from the key slot and a
//! value when opened from the value slot (the naive "a string after an
//! object is a key" heuristic breaks on string values).

/// The container nesting context.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Frame {
    Object,
    Array,
}

/// The parser state after consuming the text so far. Small by design —
/// the mask probes clone it per token.
#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    /// A value is expected now (the document start, after `{` `[` `,` `:`).
    ValueStart,
    /// Inside an object: the next string is a KEY. `first` marks the slot
    /// straight after `{` — the only one where `}` may close the (empty)
    /// object; after a `,` the close is a trailing comma.
    ObjectKey { first: bool },
    /// Inside an object: a key string completed — `:` must follow.
    ObjectColon,
    /// Inside an object: a value completed — `,` or `}` next.
    ObjectValueDone,
    /// Inside an array: a value is expected. `first` marks the slot
    /// straight after `[` — the only one where `]` may close the (empty)
    /// array; after a `,` the close is a trailing comma.
    ArrayValue { first: bool },
    /// Inside an array: a value completed — `,` or `]` next.
    ArrayValueDone,
    /// Inside a string body (the opened-in-key-slot flag distinguishes the
    /// close behavior).
    InString { key: bool },
    /// The previous char was a backslash inside a string.
    InEscape { key: bool },
    /// Inside a number literal (the digits seen so far, validated on the
    /// boundary).
    InNumber,
    /// Mid-literal: `expected` still has to arrive (true/false/null).
    InLiteral { expected: &'static str },
    /// The top-level value completed — only whitespace (or the stop) may
    /// follow.
    Done,
}

/// The JSON grammar mask: feed the accepted tokens to advance, probe the
/// candidates to mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JsonGrammar {
    stack: Vec<Frame>,
    state: State,
    /// The number-so-far, tracked for the strict RFC 8259 rules.
    number: String,
}

fn is_ws(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r')
}

impl JsonGrammar {
    pub(crate) fn new() -> Self {
        Self {
            stack: Vec::new(),
            state: State::ValueStart,
            number: String::new(),
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        match &self.state {
            State::Done => true,
            // A number ending at the text boundary is a complete document
            // (42 is valid JSON) — but it may still be extended, so the
            // mask treats it specially rather than as a hard stop.
            State::InNumber => valid_number(&self.number),
            _ => false,
        }
    }

    pub(crate) fn allows(&self, text: &str) -> bool {
        let mut probe = self.clone();
        probe.feed(text)
    }

    pub(crate) fn feed(&mut self, text: &str) -> bool {
        let mut state = self.state.clone();
        let mut stack = self.stack.clone();
        let mut number = self.number.clone();
        for ch in text.chars() {
            if !step(&mut state, &mut stack, &mut number, ch) {
                return false;
            }
        }
        self.state = state;
        self.stack = stack;
        self.number = number;
        true
    }

    pub(crate) fn mask_logits(
        &self,
        logits: &mut [f32],
        token_texts: &[String],
        stop_ids: &std::collections::HashSet<u32>,
    ) {
        for (id, logit) in logits.iter_mut().enumerate() {
            let id = id as u32;
            if self.is_done() {
                let is_stop = stop_ids.contains(&id);
                let continues_number = matches!(&self.state, State::InNumber)
                    && token_texts
                        .get(id as usize)
                        .map(|text| self.allows(text))
                        .unwrap_or(false);
                if !is_stop && !continues_number {
                    *logit = f32::NEG_INFINITY;
                }
                continue;
            }
            let text = token_texts
                .get(id as usize)
                .map(String::as_str)
                .unwrap_or("");
            if !self.allows(text) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
}

fn open_object(state: &mut State, stack: &mut Vec<Frame>) {
    stack.push(Frame::Object);
    *state = State::ObjectKey { first: true };
}

fn open_array(state: &mut State, stack: &mut Vec<Frame>) {
    stack.push(Frame::Array);
    *state = State::ArrayValue { first: true };
}

fn pop_container(state: &mut State, stack: &mut Vec<Frame>) -> bool {
    stack.pop();
    *state = if stack.is_empty() {
        State::Done
    } else if matches!(stack.last(), Some(Frame::Object)) {
        State::ObjectValueDone
    } else {
        State::ArrayValueDone
    };
    true
}

fn start_value(state: &mut State, stack: &mut Vec<Frame>, number: &mut String, ch: char) -> bool {
    match ch {
        '{' => {
            open_object(state, stack);
            true
        }
        '[' => {
            open_array(state, stack);
            true
        }
        '"' => {
            *state = State::InString { key: false };
            true
        }
        '-' | '0'..='9' => {
            number.push(ch);
            *state = State::InNumber;
            true
        }
        't' | 'f' | 'n' => {
            let expected: &'static str = match ch {
                't' => "rue",
                'f' => "alse",
                _ => "ull",
            };
            *state = State::InLiteral { expected };
            true
        }
        _ => false,
    }
}

/// One char-level transition. Returns false on a grammar violation.
fn step(
    state: &mut State,
    stack: &mut Vec<Frame>,
    number: &mut String,
    ch: char,
) -> bool {
    match &*state {
        State::ValueStart => {
            if is_ws(ch) {
                return true;
            }
            start_value(state, stack, number, ch)
        }
        State::ObjectKey { first } => {
            if is_ws(ch) {
                return true;
            }
            match ch {
                '"' => {
                    *state = State::InString { key: true };
                    true
                }
                '}' if *first => pop_container(state, stack),
                _ => false,
            }
        }
        State::ObjectColon => {
            if is_ws(ch) {
                return true;
            }
            if ch == ':' {
                *state = State::ValueStart;
                return true;
            }
            false
        }
        State::ObjectValueDone => {
            if is_ws(ch) {
                return true;
            }
            match ch {
                ',' => {
                    *state = State::ObjectKey { first: false };
                    true
                }
                '}' => pop_container(state, stack),
                _ => false,
            }
        }
        State::ArrayValue { first } => {
            if is_ws(ch) {
                return true;
            }
            match ch {
                ']' if *first => pop_container(state, stack),
                // The scalar values + the nested containers: start_value
                // handles them all (a failure leaves the state untouched).
                _ => start_value(state, stack, number, ch),
            }
        }
        State::ArrayValueDone => {
            if is_ws(ch) {
                return true;
            }
            match ch {
                ',' => {
                    *state = State::ArrayValue { first: false };
                    true
                }
                ']' => pop_container(state, stack),
                _ => false,
            }
        }
        State::InString { key } => match ch {
            '"' => {
                if *key {
                    *state = State::ObjectColon;
                    true
                } else {
                    // A value string: the containing frame stays until ITS
                    // close — only the continuation state changes.
                    *state = match stack.last() {
                        Some(Frame::Object) => State::ObjectValueDone,
                        Some(Frame::Array) => State::ArrayValueDone,
                        None => State::Done,
                    };
                    true
                }
            }
            '\\' => {
                *state = State::InEscape { key: *key };
                true
            }
            c if (c as u32) < 0x20 => false,
            _ => true,
        },
        State::InEscape { key } => {
            *state = State::InString { key: *key };
            true
        }
        State::InNumber => {
            match ch {
                c if c.is_ascii_digit() => {
                    number.push(c);
                    true
                }
                '.' if !number.contains('.') && !number.contains(['e', 'E']) => {
                    number.push('.');
                    true
                }
                'e' | 'E' if !number.contains(['e', 'E']) => {
                    number.push(ch);
                    true
                }
                '+' | '-'
                    if number.ends_with('e') || number.ends_with('E') =>
                {
                    number.push(ch);
                    true
                }
                _ => {
                    if !valid_number(number) {
                        return false;
                    }
                    number.clear();
                    match stack.last() {
                        Some(Frame::Object) => *state = State::ObjectValueDone,
                        Some(Frame::Array) => *state = State::ArrayValueDone,
                        None => *state = State::Done,
                    }
                    step(state, stack, number, ch)
                }
            }
        }
        State::InLiteral { expected } => {
            let expected_chars: Vec<char> = expected.chars().collect();
            if expected_chars.first() == Some(&ch) {
                let rest = &expected[1..];
                *state = if rest.is_empty() {
                    match stack.last() {
                        Some(Frame::Object) => State::ObjectValueDone,
                        Some(Frame::Array) => State::ArrayValueDone,
                        None => State::Done,
                    }
                } else {
                    State::InLiteral { expected: rest }
                };
                true
            } else {
                false
            }
        }
        State::Done => is_ws(ch),
    }
}

/// The strict RFC 8259 number validation over the digits seen so far (no
/// leading zeros, no trailing dot, the exponent requires digits).
fn valid_number(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut index = 0usize;
    if index < bytes.len() && bytes[index] == b'-' {
        index += 1;
    }
    if index >= bytes.len() {
        return false; // a bare '-'
    }
    if bytes[index] == b'0' {
        index += 1;
        if index < bytes.len() && bytes[index].is_ascii_digit() {
            return false; // a leading zero
        }
    } else if bytes[index].is_ascii_digit() {
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    } else {
        return false;
    }
    if index == bytes.len() {
        return true; // a bare integer
    }
    if bytes[index] == b'.' {
        index += 1;
        if index >= bytes.len() || !bytes[index].is_ascii_digit() {
            return false; // a trailing dot or a dot without digits
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    }
    if index < bytes.len() && (bytes[index] == b'e' || bytes[index] == b'E') {
        index += 1;
        if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
            index += 1;
        }
        if index >= bytes.len() {
            return false; // e without digits
        }
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
    }
    index == bytes.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds a document token-by-token (2-3 char chunks — the model-shaped
    /// tokenization) and requires every chunk to pass.
    /// Returns whether the document behaved as `expect` (accepted/rejected
    /// Feeds chunk-by-chunk; returns (never_rejected, landed_done). The
    /// per-chunk expectation cannot be uniform for the invalid documents —
    /// their violation manifests at a specific chunk, after which the
    /// state freezes — so the callers assert on the pair.
    fn chunk_behavior(document: &str, chunk: usize) -> (bool, bool, Option<usize>) {
        let mut grammar = JsonGrammar::new();
        let bytes = document.as_bytes();
        let mut index = 0;
        let mut never_rejected = true;
        let mut first_rejected_at: Option<usize> = None;
        while index < bytes.len() {
            let end = (index + chunk).min(bytes.len());
            let chunk_text = &document[index..end];
            if !grammar.allows(chunk_text) {
                never_rejected = false;
                if first_rejected_at.is_none() {
                    first_rejected_at = Some(index);
                }
            }
            grammar.feed(chunk_text);
            index = end;
        }
        (never_rejected, grammar.is_done(), first_rejected_at)
    }

    #[test]
    fn valid_documents_accept_chunk_by_chunk() {
        for document in [
            r#"{"a": 1}"#,
            r#"{"a": [1, 2.5, true, null], "b": "x"}"#,
            r#"[1, -2.5e-3, {"k": "v"}, []]"#,
            r#"{"nested": {"deep": {"x": [true, false, null]}}}"#,
            r#"{"esc": "a\"b\\c\nd"}"#,
            r#"{"empty_obj": {}, "empty_arr": []}"#,
            r#"42"#,
            r#"-0.5"#,
            r#""just a string""#,
            r#"true"#,
            r#"null"#,
        ] {
            let (never_rejected, landed_done, rejected_at) = chunk_behavior(document, 3);
            assert!(
                never_rejected && landed_done,
                "chunk 3: {document} (rejected at {rejected_at:?}, done={landed_done})"
            );
            let (never_rejected, landed_done, rejected_at) = chunk_behavior(document, 2);
            assert!(
                never_rejected && landed_done,
                "chunk 2: {document} (rejected at {rejected_at:?}, done={landed_done})"
            );
        }
    }

    #[test]
    fn invalid_documents_reject() {
        for document in [
            r#"{a: 1}"#,
            r#"{"a": 01}"#,
            r#"{"a": 1.}"#,
            r#"{"a": .5}"#,
            r#"{"a": 1e}"#,
            r#"{"a": -}"#,
            r#"{"a" 1}"#,
            r#"{"a": 1,}"#,
            r#"[1, 2,]"#,
            r#"{"a": "b"}x"#,
            r#"is not json"#,
            r#"{"a": "unterminated"#,
        ] {
            let (never_rejected, landed_done, _rejected_at) = chunk_behavior(document, 3);
            assert!(
                !never_rejected || !landed_done,
                "invalid doc behaved as valid: {document} (never_rejected={never_rejected}, done={landed_done})"
            );
        }
    }

    /// The incremental state must equal a single-shot feed over the whole
    /// text — the state machine carries no hidden history.
    #[test]
    fn incremental_matches_a_single_shot_feed() {
        let document = r#"{"a": [1, 2.5, true], "b": {"c": "d\"e"}}"#;
        let mut incremental = JsonGrammar::new();
        for ch in document.chars() {
            incremental.feed(&ch.to_string());
        }
        let mut single = JsonGrammar::new();
        assert!(single.feed(document), "the whole document must feed");
        assert_eq!(incremental, single);
        assert!(single.is_done());
    }

    /// The string-value alternation: the chunks respect the token
    /// granularity (a string is never split across the structural
    /// boundaries) and the value string inside the object closes into the
    /// object-tail state, not the key state.
    #[test]
    fn string_values_inside_objects_alternate_correctly() {
        let mut grammar = JsonGrammar::new();
        for chunk in [r#"{"a""#, r#": "#, r#""b""#, r#"}"#] {
            assert!(grammar.allows(chunk), "rejected: {chunk}");
            grammar.feed(chunk);
        }
        assert!(grammar.is_done());
    }

    /// Once the document is done, only the stop ids stay unmasked.
    #[test]
    fn done_state_masks_everything_but_the_stop_ids() {
        let mut grammar = JsonGrammar::new();
        for chunk in [r#"{"a""#, r#": 1}"#] {
            grammar.feed(chunk);
        }
        assert!(grammar.is_done());
        let token_texts = vec![
            "x".to_string(),
            "<|im_end|>".to_string(),
            "{".to_string(),
        ];
        let stops: std::collections::HashSet<u32> = [1u32].into_iter().collect();
        let mut logits = vec![1.0f32; 3];
        grammar.mask_logits(&mut logits, &token_texts, &stops);
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert!(logits[1] > f32::NEG_INFINITY);
        assert_eq!(logits[2], f32::NEG_INFINITY);
    }
}
