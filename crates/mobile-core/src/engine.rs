//! Small, synchronous C ABI. A Module never crosses threads; every output is
//! copied before the next forward, and Drop frees weights, arenas and KV cache.
use crate::{
    Backend, Catalog, StateLayout, image_input,
    prompt::{self, Turn},
    qwen,
};
use serde_json::{Value, json};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    path::Path,
    ptr::NonNull,
    time::Instant,
};

unsafe extern "C" {
    fn llava_engine_version() -> *const c_char;
    fn llava_engine_error() -> *const c_char;
    fn llava_module_load(path: *const c_char) -> *mut c_void;
    fn llava_module_destroy(handle: *mut c_void);
    fn llava_workspace_create(sizes: *const usize, count: usize) -> *mut c_void;
    fn llava_workspace_destroy(handle: *mut c_void);
    fn llava_module_load_shared(path: *const c_char, workspace: *mut c_void) -> *mut c_void;
    fn llava_module_state_copy_regions(
        handle: *mut c_void,
        regions: *const u64,
        count: usize,
        data: *mut u8,
        bytes: usize,
        restore: i32,
    ) -> i32;
    fn llava_module_forward_positions(
        handle: *mut c_void,
        kind: i32,
        input: *const c_void,
        items: usize,
        shape: *const i64,
        rank: usize,
        positions: *const i64,
        position_count: usize,
        output: *mut f32,
        output_items: usize,
    ) -> i32;
    fn llava_bf16_head(
        weights: *const u16,
        weight_items: usize,
        hidden: *const f32,
        norm: *const f32,
        width: usize,
        logits: *mut f32,
        rows: usize,
    ) -> i32;

    fn llava_module_forward(
        handle: *mut c_void,
        kind: i32,
        input: *const c_void,
        items: usize,
        shape: *const i64,
        rank: usize,
        position: i64,
        output: *mut f32,
        output_items: usize,
    ) -> i32;
}
pub fn version() -> String {
    unsafe {
        CStr::from_ptr(llava_engine_version())
            .to_string_lossy()
            .into_owned()
    }
}
fn error() -> String {
    unsafe {
        CStr::from_ptr(llava_engine_error())
            .to_string_lossy()
            .into_owned()
    }
}
pub struct Module(NonNull<c_void>);
impl Module {
    pub fn load(path: &Path) -> Result<Self, String> {
        let path =
            CString::new(path.to_str().ok_or("invalid_native_path")?).map_err(|e| e.to_string())?;
        NonNull::new(unsafe { llava_module_load(path.as_ptr()) })
            .map(Self)
            .ok_or_else(error)
    }
    fn forward(
        &mut self,
        kind: i32,
        input: *const c_void,
        items: usize,
        shape: &[i64],
        position: i64,
        output: &mut [f32],
    ) -> Result<(), String> {
        let result = unsafe {
            llava_module_forward(
                self.0.as_ptr(),
                kind,
                input,
                items,
                shape.as_ptr(),
                shape.len(),
                position,
                output.as_mut_ptr(),
                output.len(),
            )
        };
        if result == 0 { Ok(()) } else { Err(error()) }
    }
    pub fn tokens(&mut self, input: &[i64], output: &mut [f32]) -> Result<(), String> {
        self.forward(
            0,
            input.as_ptr().cast(),
            input.len(),
            &[1, input.len() as i64],
            -1,
            output,
        )
    }
    pub fn floats(
        &mut self,
        input: &[f32],
        shape: &[i64],
        position: Option<usize>,
        output: &mut [f32],
    ) -> Result<(), String> {
        self.forward(
            1,
            input.as_ptr().cast(),
            input.len(),
            shape,
            position.map_or(-1, |p| p as i64),
            output,
        )
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        unsafe { llava_module_destroy(self.0.as_ptr()) }
    }
}

// Observe actual handle lifetimes, including early return/cancellation. A
// loaded handle describes weight residency, not physically resident mmap pages.
struct TrackedModule<'a> {
    module: Option<Module>,
    emit: &'a dyn Fn(Value),
    component: String,
    layer: Option<usize>,
}
impl<'a> TrackedModule<'a> {
    fn load(
        path: &Path,
        workspace: Option<&Workspace>,
        emit: &'a dyn Fn(Value),
        component: String,
        layer: Option<usize>,
    ) -> Result<Self, String> {
        emit(json!({"type":"trace","action":"loading","component":component,"layer":layer}));
        let module = if let Some(w) = workspace {
            Module::shared(path, w)?
        } else {
            Module::load(path)?
        };
        emit(json!({"type":"trace","action":"loaded","component":component,"layer":layer}));
        Ok(Self {
            module: Some(module),
            emit,
            component,
            layer,
        })
    }
    fn observe(&self, action: &str) {
        (self.emit)(
            json!({"type":"trace","action":action,"component":self.component,"layer":self.layer}),
        );
    }
}
impl std::ops::Deref for TrackedModule<'_> {
    type Target = Module;
    fn deref(&self) -> &Module {
        self.module.as_ref().unwrap()
    }
}
impl std::ops::DerefMut for TrackedModule<'_> {
    fn deref_mut(&mut self) -> &mut Module {
        self.module.as_mut().unwrap()
    }
}
impl Drop for TrackedModule<'_> {
    fn drop(&mut self) {
        drop(self.module.take());
        self.observe("unloaded");
    }
}

fn select(logits: &[f32]) -> Result<u32, String> {
    let mut best = None;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err("nonfinite_native_logits".into());
        }
        if best.is_none_or(|(_, prev)| v > prev) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i as u32).ok_or("empty_logits".into())
}

// The allocator is retained by each C++ module as well as this owner.
struct Workspace(NonNull<c_void>);
impl Drop for Workspace {
    fn drop(&mut self) {
        unsafe { llava_workspace_destroy(self.0.as_ptr()) }
    }
}
impl Module {
    fn shared(path: &Path, workspace: &Workspace) -> Result<Self, String> {
        let path =
            CString::new(path.to_str().ok_or("invalid_native_path")?).map_err(|e| e.to_string())?;
        NonNull::new(unsafe { llava_module_load_shared(path.as_ptr(), workspace.0.as_ptr()) })
            .map(Self)
            .ok_or_else(error)
    }
    fn state(
        &mut self,
        layout: &StateLayout,
        data: &mut [u8],
        restore: bool,
    ) -> Result<(), String> {
        let result = unsafe {
            llava_module_state_copy_regions(
                self.0.as_ptr(),
                layout.regions.as_ptr().cast(),
                layout.regions.len(),
                data.as_mut_ptr(),
                data.len(),
                restore as i32,
            )
        };
        if result == 0 { Ok(()) } else { Err(error()) }
    }
    fn positioned(
        &mut self,
        input: &[f32],
        shape: &[i64],
        positions: &[i64],
        output: &mut [f32],
    ) -> Result<(), String> {
        let result = unsafe {
            llava_module_forward_positions(
                self.0.as_ptr(),
                1,
                input.as_ptr().cast(),
                input.len(),
                shape.as_ptr(),
                shape.len(),
                positions.as_ptr(),
                positions.len(),
                output.as_mut_ptr(),
                output.len(),
            )
        };
        if result == 0 { Ok(()) } else { Err(error()) }
    }
}

struct Layers<'a> {
    root: &'a Path,
    catalog: &'a Catalog,
    backend: Backend,
    modules: Vec<Option<TrackedModule<'a>>>,
    states: Vec<Option<Vec<u8>>>,
    workspace: Option<Workspace>,
    emit: &'a dyn Fn(Value),
}
impl<'a> Layers<'a> {
    fn new(
        root: &'a Path,
        catalog: &'a Catalog,
        backend: Backend,
        emit: &'a dyn Fn(Value),
    ) -> Result<Self, String> {
        if !catalog.supports(backend) {
            return Err("unsupported_backend".into());
        }
        let workspace = if backend != Backend::Resident {
            let mut sizes: Vec<usize> = vec![];
            for layout in &catalog.state_layouts {
                sizes.resize(sizes.len().max(layout.planned_sizes.len()), 0);
                for (i, &size) in layout.planned_sizes.iter().enumerate() {
                    sizes[i] = sizes[i].max(size);
                }
            }
            Some(Workspace(
                NonNull::new(unsafe { llava_workspace_create(sizes.as_ptr(), sizes.len()) })
                    .ok_or_else(error)?,
            ))
        } else {
            None
        };
        Ok(Self {
            root,
            catalog,
            backend,
            modules: (0..catalog.layer_count).map(|_| None).collect(),
            states: (0..catalog.layer_count).map(|_| None).collect(),
            workspace,
            emit,
        })
    }
    fn apply(
        &mut self,
        index: usize,
        input: &[f32],
        output: &mut [f32],
        start: usize,
        positions: Option<&[[i64; 4]]>,
        checkpoint: &dyn Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        checkpoint()?;
        let path = self.root.join(format!("text/layer-{index:02}.pte"));
        let mut module = match self.modules[index].take() {
            Some(m) => m,
            None => TrackedModule::load(
                &path,
                self.workspace.as_ref(),
                self.emit,
                format!("layer-{index:02}"),
                Some(index),
            )?,
        };
        if self.workspace.is_some() {
            module.observe("restoring");
            let layout = &self.catalog.state_layouts[index];
            // A new request starts with zero caches, including hybrid modules
            // whose load_method may have overwritten another layer's arena.
            let state = self.states[index].get_or_insert_with(|| vec![0; layout.bytes]);
            module.state(layout, state, true)?;
        }
        let h = self.catalog.hidden_size;
        let n = input.len() / h;
        module.observe("computing");
        for offset in (0..n).step_by(self.catalog.max_prefill_tokens) {
            checkpoint()?;
            let end = (offset + self.catalog.max_prefill_tokens).min(n);
            let shape = [1, (end - offset) as i64, h as i64];
            if let Some(pos) = positions {
                module.positioned(
                    &input[offset * h..end * h],
                    &shape,
                    &pos[offset],
                    &mut output[offset * h..end * h],
                )?;
            } else {
                module.floats(
                    &input[offset * h..end * h],
                    &shape,
                    Some(start + offset),
                    &mut output[offset * h..end * h],
                )?;
            }
            if n > 1 && (end == n || end % 16 == 0) {
                (self.emit)(
                    json!({"type":"trace","action":"progress","component":module.component,"layer":index,"current":end,"total":n}),
                );
            }
        }
        module.observe("computed");
        if self.workspace.is_some() {
            module.state(
                &self.catalog.state_layouts[index],
                self.states[index].as_mut().unwrap(),
                false,
            )?;
        }
        if self.backend == Backend::Resident
            || (self.backend == Backend::Hybrid && self.catalog.retained_layers.contains(&index))
        {
            module.observe("retained");
            self.modules[index] = Some(module);
        }
        Ok(())
    }
}

struct TextIo<'a> {
    root: &'a Path,
    catalog: &'a Catalog,
    backend: Backend,
    embedding: Option<TrackedModule<'a>>,
    head: Option<TrackedModule<'a>>,
    tied: Option<memmap2::Mmap>,
    norm: Vec<f32>,
    emit: &'a dyn Fn(Value),
}
impl<'a> TextIo<'a> {
    fn new(
        root: &'a Path,
        catalog: &'a Catalog,
        backend: Backend,
        emit: &'a dyn Fn(Value),
    ) -> Result<Self, String> {
        let (tied, norm) = if catalog.is_qwen() {
            emit(json!({"type":"trace","action":"loading","component":"tied_weights"}));
            let file = std::fs::File::open(root.join("text/tied-embedding.bf16"))
                .map_err(|e| e.to_string())?;
            if file.metadata().map_err(|e| e.to_string())?.len()
                != (catalog.vocab_size * catalog.hidden_size * 2) as u64
            {
                return Err("invalid_tied_weights".into());
            }
            // Imported weights are immutable and selection/import is locked for
            // the entire request. Mapping never outlives this request.
            let map =
                unsafe { memmap2::MmapOptions::new().map(&file) }.map_err(|e| e.to_string())?;
            let bytes = std::fs::read(root.join("text/norm.f32")).map_err(|e| e.to_string())?;
            if bytes.len() != catalog.hidden_size * 4 {
                return Err("invalid_norm".into());
            }
            emit(json!({"type":"trace","action":"loaded","component":"tied_weights"}));
            (
                Some(map),
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
            )
        } else {
            (None, vec![])
        };
        Ok(Self {
            root,
            catalog,
            backend,
            embedding: None,
            head: None,
            tied,
            norm,
            emit,
        })
    }
    fn embed(
        &mut self,
        ids: &[u32],
        output: &mut [f32],
        checkpoint: &dyn Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        let h = self.catalog.hidden_size;
        if let Some(weights) = &self.tied {
            (self.emit)(json!({"type":"trace","action":"computing","component":"tied_weights"}));
            for (i, &id) in ids.iter().enumerate() {
                if id as usize >= self.catalog.vocab_size {
                    return Err("invalid_token".into());
                }
                let row = &weights[id as usize * h * 2..(id as usize + 1) * h * 2];
                for (j, b) in row.chunks_exact(2).enumerate() {
                    output[i * h + j] =
                        f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
                }
            }
        } else {
            let mut module = match self.embedding.take() {
                Some(m) => m,
                None => TrackedModule::load(
                    &self.root.join("text/embedding.pte"),
                    None,
                    self.emit,
                    "embedding".into(),
                    None,
                )?,
            };
            module.observe("computing");
            for (i, chunk) in ids.chunks(self.catalog.max_prefill_tokens).enumerate() {
                checkpoint()?;
                let ids: Vec<i64> = chunk
                    .iter()
                    .map(|&v| {
                        if v == self.catalog.image_token_id {
                            0
                        } else {
                            v as i64
                        }
                    })
                    .collect();
                let start = i * self.catalog.max_prefill_tokens * h;
                module.tokens(&ids, &mut output[start..start + ids.len() * h])?;
            }
            if self.backend == Backend::Resident {
                module.observe("retained");
                self.embedding = Some(module);
            }
        }
        Ok(())
    }
    fn logits(&mut self, hidden: &[f32], output: &mut [f32]) -> Result<(), String> {
        if let Some(weights) = &self.tied {
            (self.emit)(json!({"type":"trace","action":"computing","component":"tied_weights"}));
            let result = unsafe {
                llava_bf16_head(
                    weights.as_ptr().cast(),
                    weights.len() / 2,
                    hidden.as_ptr(),
                    self.norm.as_ptr(),
                    self.catalog.hidden_size,
                    output.as_mut_ptr(),
                    output.len(),
                )
            };
            if result != 0 {
                return Err(error());
            }
        } else {
            let mut module = match self.head.take() {
                Some(m) => m,
                None => TrackedModule::load(
                    &self.root.join("text/output.pte"),
                    None,
                    self.emit,
                    "output".into(),
                    None,
                )?,
            };
            module.observe("computing");
            module.floats(
                hidden,
                &[1, 1, self.catalog.hidden_size as i64],
                None,
                output,
            )?;
            if self.backend != Backend::Compact {
                module.observe("retained");
                self.head = Some(module);
            }
        }
        Ok(())
    }
}
impl Drop for TextIo<'_> {
    fn drop(&mut self) {
        if let Some(map) = self.tied.take() {
            drop(map);
            (self.emit)(json!({"type":"trace","action":"unloaded","component":"tied_weights"}));
        }
    }
}

pub fn generate(
    root: &Path,
    catalog: &Catalog,
    question: &str,
    history: &[Turn],
    image: Option<&str>,
    checkpoint: &dyn Fn() -> Result<(), String>,
    emit: &dyn Fn(Value),
) -> Result<Value, String> {
    generate_with_backend(
        root,
        catalog,
        Backend::Resident,
        question,
        history,
        image,
        checkpoint,
        emit,
    )
}

/// Checkpoints run between native operations, with synchronous RAII cleanup on
/// cancel/error. Shared arenas and cache snapshots never escape one request.
pub fn generate_with_backend(
    root: &Path,
    catalog: &Catalog,
    backend: Backend,
    question: &str,
    history: &[Turn],
    image: Option<&str>,
    checkpoint: &dyn Fn() -> Result<(), String>,
    emit: &dyn Fn(Value),
) -> Result<Value, String> {
    let started = Instant::now();
    if version()
        != format!(
            "executorch-{}/{}",
            catalog.runtime_version, catalog.runtime_commit
        )
    {
        return Err("runtime_version_mismatch".into());
    }
    if !catalog.supports(backend) {
        return Err("unsupported_backend".into());
    }
    checkpoint()?;
    let tokenizer = if catalog.is_qwen() {
        tokenizers::Tokenizer::from_file(root.join("processor/tokenizer.json"))
            .map_err(|e| e.to_string())?
    } else {
        prompt::load_tokenizer(&root.join("processor/tokenizer.json"))?
    };
    let prepared = if catalog.is_qwen() {
        qwen::prepare(&tokenizer, catalog, question, history, image.is_some())?
    } else {
        prompt::prepare(&tokenizer, catalog, question, history, image.is_some())?
    };
    if prepared.ids.iter().any(|&id| {
        id as usize >= catalog.vocab_size || (image.is_none() && id == catalog.image_token_id)
    }) {
        return Err("invalid_token_input".into());
    }
    let (n, h) = (prepared.ids.len(), catalog.hidden_size);
    emit(
        json!({"type":"trace","action":"context","inputTokens":n,"layerCount":catalog.layer_count,"maxNewTokens":catalog.max_new_tokens}),
    );
    let mut features = None;
    let vision_start = Instant::now();
    if let Some(data) = image {
        let (pixels, shape) = if catalog.is_qwen() {
            (qwen::pixels(data)?, vec![400, 1536])
        } else {
            (
                image_input::normalize(&image_input::canonical(&image_input::decode(data)?)),
                vec![1, 3, 336, 336],
            )
        };
        checkpoint()?;
        emit(json!({"type":"phase","phase":"loading_vision"}));
        let mut vision =
            TrackedModule::load(&root.join("vision.pte"), None, emit, "vision".into(), None)?;
        checkpoint()?;
        emit(json!({"type":"phase","phase":"analyzing_image"}));
        let mut output = vec![0.0; catalog.image_tokens * h];
        vision.observe("computing");
        vision.floats(&pixels, &shape, None, &mut output)?;
        features = Some(output);
    }
    let vision_ms = vision_start.elapsed().as_secs_f64() * 1000.0;
    let mut io = TextIo::new(root, catalog, backend, emit)?;
    let mut layers = Layers::new(root, catalog, backend, emit)?;
    let mut logits = vec![0.0; catalog.vocab_size];
    let mut a = vec![0.0; n * h];
    let mut b = a.clone();
    let positions = if catalog.is_qwen() {
        Some(qwen::positions(&prepared.ids, catalog.image_token_id))
    } else {
        None
    };
    let prefill_start = Instant::now();
    emit(json!({"type":"phase","phase":"prefill","current":0,"total":catalog.layer_count}));
    io.embed(&prepared.ids, &mut a, checkpoint)?;
    let mut cursor = 0;
    for (i, &id) in prepared.ids.iter().enumerate() {
        if id == catalog.image_token_id {
            let values = features.as_ref().ok_or("missing_image_features")?;
            a[i * h..(i + 1) * h].copy_from_slice(&values[cursor * h..(cursor + 1) * h]);
            cursor += 1;
        }
    }
    drop(features);
    for i in 0..catalog.layer_count {
        layers.apply(i, &a, &mut b, 0, positions.as_deref(), checkpoint)?;
        std::mem::swap(&mut a, &mut b);
        emit(json!({"type":"phase","phase":"prefill","current":i+1,"total":catalog.layer_count}));
    }
    checkpoint()?;
    io.logits(&a[(n - 1) * h..n * h], &mut logits)?;
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
    a.truncate(h);
    b.truncate(h);
    let mut generated = Vec::new();
    let mut text = String::new();
    let mut first_ms = 0.0;
    let decoding = Instant::now();
    emit(json!({"type":"phase","phase":"generating"}));
    for step in 0..catalog.max_new_tokens {
        checkpoint()?;
        let token = select(&logits)?;
        generated.push(token);
        emit(json!({"type":"trace","action":"token","generatedTokens":generated.len()}));
        if step == 0 {
            first_ms = started.elapsed().as_secs_f64() * 1000.0;
        }
        text = tokenizer
            .decode(&generated, true)
            .map_err(|e| e.to_string())?;
        emit(json!({"type":"text","text":text}));
        if catalog.is_eos(token) || step + 1 == catalog.max_new_tokens {
            break;
        }
        io.embed(&[token], &mut a, checkpoint)?;
        let pos = positions.as_ref().map(|p| {
            let last = p.last().unwrap();
            let next = last[1..].iter().max().unwrap() + 1 + step as i64;
            [[(n + step) as i64, next, next, next]]
        });
        for i in 0..catalog.layer_count {
            layers.apply(
                i,
                &a,
                &mut b,
                n + step,
                pos.as_ref().map(|p| &p[..]),
                checkpoint,
            )?;
            std::mem::swap(&mut a, &mut b);
        }
        checkpoint()?;
        io.logits(&a, &mut logits)?;
    }
    checkpoint()?;
    Ok(json!({"type":"complete","text":text,"metrics":{
        "runtime":version(),"backend":backend,"modelId":catalog.model_id,"modelFingerprint":catalog.fingerprint,
        "inputTokens":n,"generatedTokens":generated.len(),"generatedTokenIds":generated,"historyTurnsUsed":prepared.history_used,
        "coldTtftMs":first_ms,"visionMs":vision_ms,"prefillMs":prefill_ms,
        "decodeTokensPerSecond":(generated.len().saturating_sub(1) as f64)/decoding.elapsed().as_secs_f64(),
        "totalMs":started.elapsed().as_secs_f64()*1000.0,"finishReason":if generated.last().is_some_and(|&v| catalog.is_eos(v)) {"eos"} else {"length"}
    }}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn greedy_ties_choose_first_and_nonfinite_is_rejected() {
        assert_eq!(select(&[1.0, 3.0, 3.0]).unwrap(), 1);
        assert!(select(&[f32::NAN]).is_err());
    }
}
