use crate::Catalog;
use serde::{Deserialize, Serialize};
use std::path::Path;
use tokenizers::Tokenizer;
use tokenizers::{
    normalizers::NormalizerWrapper,
    pre_tokenizers::metaspace::{Metaspace, PrependScheme},
};

pub fn load_tokenizer(path: &Path) -> Result<Tokenizer, String> {
    let mut tokenizer = Tokenizer::from_file(path).map_err(|e| e.to_string())?;
    // Transformers 5's LlamaTokenizer(legacy=false) replaces the saved legacy
    // prepend normalizer with a first-segment-only Metaspace pre-tokenizer.
    // Loading tokenizer.json alone incorrectly adds a space after <image>.
    tokenizer.with_normalizer(None::<NormalizerWrapper>);
    tokenizer.with_pre_tokenizer(Some(Metaspace::new('▁', PrependScheme::First, false)));
    Ok(tokenizer)
}

#[derive(Clone, Deserialize, Serialize)]
pub struct Turn {
    pub user: String,
    pub assistant: String,
}
pub struct PreparedPrompt {
    pub ids: Vec<u32>,
    pub history_used: usize,
    pub rendered: String,
}

pub fn render(system: &str, question: &str, history: &[Turn], image: bool) -> String {
    let mut text = system.to_string();
    for (index, turn) in history.iter().enumerate() {
        text.push_str("USER: ");
        if image && index == 0 {
            text.push_str("<image>\n");
        }
        text.push_str(&turn.user);
        text.push_str(" ASSISTANT: ");
        text.push_str(&turn.assistant);
        text.push(' ');
    }
    text.push_str("USER: ");
    if image && history.is_empty() {
        text.push_str("<image>\n");
    }
    text.push_str(question);
    text.push_str(" ASSISTANT:");
    text
}

pub fn prepare(
    tokenizer: &Tokenizer,
    catalog: &Catalog,
    question: &str,
    history: &[Turn],
    image: bool,
) -> Result<PreparedPrompt, String> {
    for start in 0..=history.len() {
        let rendered = render(&catalog.system_prompt, question, &history[start..], image);
        let expanded = if image {
            rendered.replace("<image>", &"<image>".repeat(catalog.image_tokens))
        } else {
            rendered.clone()
        };
        let ids = tokenizer
            .encode(expanded, true)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec();
        if image
            && ids
                .iter()
                .filter(|&&id| id == catalog.image_token_id)
                .count()
                != catalog.image_tokens
        {
            return Err("invalid_image_token_span".into());
        }
        if ids.len() + catalog.max_new_tokens <= catalog.context_length {
            return Ok(PreparedPrompt {
                ids,
                history_used: history.len() - start,
                rendered,
            });
        }
    }
    Err("context_budget_exceeded".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_is_attached_only_to_first_retained_turn() {
        let history = vec![Turn {
            user: "first".into(),
            assistant: "answer".into(),
        }];
        assert_eq!(
            render("system ", "next", &history, true),
            "system USER: <image>\nfirst ASSISTANT: answer USER: next ASSISTANT:"
        );
        assert_eq!(
            render("system ", "next", &[], true),
            "system USER: <image>\nnext ASSISTANT:"
        );
    }
}
