//! Fixed single-image Qwen3.5 profile: 320px, 100 vision tokens, no thinking.
use crate::{
    Catalog, image_input,
    prompt::{PreparedPrompt, Turn},
};
use tokenizers::Tokenizer;

pub fn prepare(
    tokenizer: &Tokenizer,
    catalog: &Catalog,
    question: &str,
    history: &[Turn],
    image: bool,
) -> Result<PreparedPrompt, String> {
    for start in 0..=history.len() {
        let history = &history[start..];
        let mut rendered = format!(
            "<|im_start|>system\n{}<|im_end|>\n",
            catalog.system_prompt.trim()
        );
        let image_marker = "<|vision_start|><|image_pad|><|vision_end|>";
        for (index, turn) in history.iter().enumerate() {
            rendered.push_str(&format!(
                "<|im_start|>user\n{}{}<|im_end|>\n<|im_start|>assistant\n{}<|im_end|>\n",
                if image && index == 0 {
                    image_marker
                } else {
                    ""
                },
                turn.user.trim(),
                turn.assistant.trim()
            ));
        }
        rendered.push_str(&format!(
            "<|im_start|>user\n{}{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            if image && history.is_empty() {
                image_marker
            } else {
                ""
            },
            question.trim()
        ));
        let expanded = rendered.replace(
            "<|image_pad|>",
            &"<|image_pad|>".repeat(catalog.image_tokens),
        );
        let ids = tokenizer
            .encode(expanded, false)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec();
        if ids.iter().filter(|&&v| v == catalog.image_token_id).count()
            != if image { catalog.image_tokens } else { 0 }
        {
            return Err("invalid_image_token_span".into());
        }
        if ids.len() + catalog.max_new_tokens <= catalog.context_length {
            return Ok(PreparedPrompt {
                ids,
                rendered,
                history_used: history.len(),
            });
        }
    }
    Err("context_budget_exceeded".into())
}

pub fn positions(ids: &[u32], image_token: u32) -> Vec<[i64; 4]> {
    let mut next = 0i64;
    let mut image_start = 0;
    let mut image_index = 0;
    ids.iter()
        .enumerate()
        .map(|(i, &id)| {
            let coords = if id == image_token {
                if image_index == 0 {
                    image_start = next;
                    next += 10;
                }
                let c = [
                    image_start,
                    image_start + image_index / 10,
                    image_start + image_index % 10,
                ];
                image_index += 1;
                c
            } else {
                let c = [next; 3];
                next += 1;
                c
            };
            [i as i64, coords[0], coords[1], coords[2]]
        })
        .collect()
}

pub fn pixels(data_url: &str) -> Result<Vec<f32>, String> {
    let rgb = image_input::canonical_size(&image_input::decode(data_url)?, 320);
    let mut output = Vec::with_capacity(400 * 1536);
    // Qwen2VL processor view/permute: merged block, patch within block,
    // channel, repeated temporal frame, patch y, patch x.
    for by in 0..10 {
        for bx in 0..10 {
            for py in 0..2 {
                for px in 0..2 {
                    for c in 0..3 {
                        for _t in 0..2 {
                            for y in 0..16 {
                                for x in 0..16 {
                                    let value = rgb
                                        .get_pixel(bx * 32 + px * 16 + x, by * 32 + py * 16 + y)[c];
                                    output.push((value as f32 * (1.0f32 / 255.0) - 0.5) / 0.5);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_grid_compresses_rotary_positions_but_not_cache_indices() {
        let mut ids = vec![123, 456];
        ids.extend(vec![248056; 100]);
        ids.push(789);
        let p = positions(&ids, 248056);
        assert_eq!(p[2], [2, 2, 2, 2]);
        assert_eq!(p[101], [101, 2, 11, 11]);
        assert_eq!(p[102], [102, 12, 12, 12]);
    }
}
