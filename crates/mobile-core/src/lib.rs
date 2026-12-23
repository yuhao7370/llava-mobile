#[cfg(feature = "native")]
pub mod engine;
pub mod image_input;
pub mod prompt;
pub mod qwen;

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Backend {
    #[default]
    Resident,
    Compact,
    Hybrid,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StateLayout {
    pub regions: Vec<[u64; 3]>,
    pub bytes: usize,
    pub planned_sizes: Vec<usize>,
    pub artifact_sha256: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Catalog {
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub state_layouts: Vec<StateLayout>,
    #[serde(default)]
    pub retained_layers: Vec<usize>,
    #[serde(default)]
    pub extra_eos_token_ids: Vec<u32>,
    pub schema: u32,
    pub id: String,
    pub model_id: String,
    pub fingerprint: String,
    pub runtime_version: String,
    pub runtime_commit: String,
    pub text_build_id: String,
    pub context_length: usize,
    pub max_prefill_tokens: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layer_count: usize,
    pub image_tokens: usize,
    pub image_token_id: u32,
    pub eos_token_id: u32,
    pub max_new_tokens: usize,
    pub system_prompt: String,
    pub total_bytes: u64,
    pub files: Vec<ModelFile>,
}
impl Catalog {
    pub fn parse(json: &str) -> Result<Self, String> {
        let value: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if value.schema != 1
            || value.context_length > 1024
            || value.context_length < 64
            || value.max_prefill_tokens == 0
            || value.max_prefill_tokens > 32
            || value.hidden_size == 0
            || value.hidden_size > 16384
            || value.layer_count == 0
            || value.layer_count > 64
            || value.max_new_tokens == 0
            || value.max_new_tokens > 128
            || value.fingerprint.len() != 64
            || value.id.is_empty()
            || value.id == "."
            || value.id == ".."
            || !value
                .id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'.')
        {
            return Err("invalid_model_catalog".into());
        }
        for file in &value.files {
            safe_path(Path::new("."), &file.path)?;
        }
        if !value.architecture.is_empty()
            && !["llava", "qwen3.5"].contains(&value.architecture.as_str())
        {
            return Err("unsupported_architecture".into());
        }
        if !value.state_layouts.is_empty() {
            if value.state_layouts.len() != value.layer_count {
                return Err("invalid_state_layout_count".into());
            }
            for (i, layout) in value.state_layouts.iter().enumerate() {
                if layout.planned_sizes.is_empty()
                    || layout.planned_sizes.len() > 64
                    || layout.planned_sizes.iter().any(|&v| v > 1024 * 1024 * 1024)
                    || layout.planned_sizes.iter().sum::<usize>() > 1024 * 1024 * 1024
                    || layout.regions.is_empty()
                    || layout.regions.len() > 64
                    || layout.bytes > 128 * 1024 * 1024
                    || !value.files.iter().any(|f| {
                        f.path == format!("text/layer-{i:02}.pte")
                            && f.sha256 == layout.artifact_sha256
                    })
                {
                    return Err("invalid_state_layout".into());
                }
                let mut total = 0u64;
                for (j, &[id, offset, length]) in layout.regions.iter().enumerate() {
                    let size = *layout
                        .planned_sizes
                        .get(id as usize)
                        .ok_or("invalid_state_buffer")? as u64;
                    if length == 0 || offset > size || length > size - offset {
                        return Err("invalid_state_bounds".into());
                    }
                    if layout.regions[..j]
                        .iter()
                        .any(|r| r[0] == id && offset < r[1] + r[2] && r[1] < offset + length)
                    {
                        return Err("overlapping_state_regions".into());
                    }
                    total += length;
                }
                if total != layout.bytes as u64 {
                    return Err("invalid_state_bytes".into());
                }
            }
        }
        Ok(value)
    }
    pub fn is_qwen(&self) -> bool {
        self.architecture == "qwen3.5"
    }
    pub fn is_eos(&self, token: u32) -> bool {
        token == self.eos_token_id || self.extra_eos_token_ids.contains(&token)
    }
    pub fn supports(&self, backend: Backend) -> bool {
        backend == Backend::Resident || !self.state_layouts.is_empty()
    }
}
pub fn safe_path(root: &Path, relative: &str) -> Result<PathBuf, String> {
    if relative.is_empty()
        || relative.contains('\\')
        || relative
            .split('/')
            .any(|s| s.is_empty() || s == "." || s == ".." || s.contains(':'))
    {
        return Err("invalid_model_path".into());
    }
    Ok(root.join(relative))
}

#[cfg(test)]
mod catalog_tests {
    use super::*;
    const QWEN: &str = include_str!("../../../apps/chat/src-tauri/mobile-qwen.json");
    const LLAVA: &str = include_str!("../../../apps/chat/src-tauri/mobile-model.json");

    #[test]
    fn shipped_catalogs_bind_all_three_modes_to_exact_layer_hashes() {
        for text in [QWEN, LLAVA] {
            let model = Catalog::parse(text).unwrap();
            for mode in [Backend::Resident, Backend::Compact, Backend::Hybrid] {
                assert!(model.supports(mode));
            }
            assert_eq!(
                model.files.iter().map(|f| f.bytes).sum::<u64>(),
                model.total_bytes
            );
        }
    }
    #[test]
    fn invalid_shared_state_is_rejected_before_ffi() {
        let good: serde_json::Value = serde_json::from_str(QWEN).unwrap();
        let mut wrong_hash = good.clone();
        wrong_hash["stateLayouts"][0]["artifactSha256"] = serde_json::json!("wrong");
        assert!(Catalog::parse(&wrong_hash.to_string()).is_err());
        let mut out_of_bounds = good.clone();
        out_of_bounds["stateLayouts"][0]["regions"][0][1] = serde_json::json!(u64::MAX);
        assert!(Catalog::parse(&out_of_bounds.to_string()).is_err());
        let mut overlap = good;
        overlap["stateLayouts"][0]["regions"][1] = overlap["stateLayouts"][0]["regions"][0].clone();
        assert!(Catalog::parse(&overlap.to_string()).is_err());
    }
}
