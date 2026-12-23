use base64::Engine;
use llava_mobile_core::{Backend, Catalog, engine};
use serde_json::Value;
use std::{
    cell::{Cell, RefCell},
    path::PathBuf,
};

fn floats(path: impl AsRef<std::path::Path>) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn close(actual: &[f32], reference: &[f32]) {
    assert_eq!(actual.len(), reference.len());
    let error: f64 = actual
        .iter()
        .zip(reference)
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum();
    let norm: f64 = reference.iter().map(|&v| (v as f64).powi(2)).sum();
    assert!(
        (error / norm.max(1e-20)).sqrt() < 1e-3,
        "native relative L2: {}",
        (error / norm).sqrt()
    );
}

fn main() -> Result<(), String> {
    let root = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("expected fixture directory")?,
    );
    let backend: Backend = serde_json::from_value(serde_json::json!(
        std::env::args().nth(2).unwrap_or("resident".into())
    ))
    .map_err(|e| e.to_string())?;
    let catalog = Catalog::parse(
        &std::fs::read_to_string(root.join("catalog.json")).map_err(|e| e.to_string())?,
    )?;
    let expected: Value = serde_json::from_slice(
        &std::fs::read(root.join("expected.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    for _ in 0..2 {
        let traces = RefCell::new(Vec::new());
        let result = engine::generate_with_backend(
            &root,
            &catalog,
            backend,
            "Say hello.",
            &[],
            None,
            &|| Ok(()),
            &|event| {
                if event["type"] == "trace" {
                    traces.borrow_mut().push(event);
                }
            },
        )?;
        assert_eq!(result["metrics"]["generatedTokenIds"], expected["tokens"]);
        assert_eq!(result["text"], expected["text"]);
        verify_traces(
            &traces.borrow(),
            2,
            backend,
            expected["tokens"].as_array().unwrap().len(),
        );
    }
    let checks = Cell::new(0);
    let cancelled_traces = RefCell::new(Vec::new());
    let result = engine::generate_with_backend(
        &root,
        &catalog,
        backend,
        "Say hello.",
        &[],
        None,
        &|| {
            checks.set(checks.get() + 1);
            if checks.get() > 8 {
                Err("cancelled".into())
            } else {
                Ok(())
            }
        },
        &|event| {
            if event["type"] == "trace" {
                cancelled_traces.borrow_mut().push(event);
            }
        },
    );
    assert_eq!(result.unwrap_err(), "cancelled");
    verify_balanced_handles(&cancelled_traces.borrow());
    // A cancelled session must release all modules and allow a clean reload.
    let result = engine::generate_with_backend(
        &root,
        &catalog,
        backend,
        "Say hello.",
        &[],
        None,
        &|| Ok(()),
        &|_| {},
    )?;
    assert_eq!(result["metrics"]["generatedTokenIds"], expected["tokens"]);
    assert!(engine::Module::load(&root.join("missing.pte")).is_err());
    {
        let mut layer = engine::Module::load(&root.join("text/layer-00.pte"))?;
        for (i, case) in expected["layers"].as_array().unwrap().iter().enumerate() {
            let input = floats(root.join(format!("layer-{i}-input.f32")));
            let mut output = vec![0.0; input.len()];
            layer.floats(
                &input,
                &[1, case["length"].as_i64().unwrap(), 128],
                Some(case["position"].as_u64().unwrap() as usize),
                &mut output,
            )?;
            close(&output, &floats(root.join(format!("layer-{i}-output.f32"))));
        }
        assert!(
            layer
                .floats(&[0.0], &[1, 1, 128], Some(0), &mut [0.0])
                .is_err()
        );
    }
    {
        let mut vision = engine::Module::load(&root.join("vision.pte"))?;
        let mut output = vec![0.0; 576 * 128];
        vision.floats(
            &floats(root.join("pixels.f32")),
            &[1, 3, 336, 336],
            None,
            &mut output,
        )?;
        close(&output, &floats(root.join("vision.f32")));
    }
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD
            .encode(std::fs::read(root.join("image.png")).unwrap())
    );
    let result = engine::generate_with_backend(
        &root,
        &catalog,
        backend,
        "Describe.",
        &[],
        Some(&image),
        &|| Ok(()),
        &|_| {},
    )?;
    assert_eq!(
        result["metrics"]["generatedTokenIds"],
        expected["imageTokens"]
    );
    assert_eq!(result["text"], expected["imageText"]);
    println!(
        "PASS: small native LLaVA vision + 2-layer quantized text, 576 image tokens, chunked prefill + cached greedy decode, numerical layer checks, repeat, cancel + reload, handle trace balance and invalid input; {}",
        engine::version()
    );
    Ok(())
}

fn verify_balanced_handles(events: &[Value]) {
    let mut loaded = std::collections::BTreeSet::new();
    for event in events {
        let name = event["component"].as_str().unwrap_or("");
        match event["action"].as_str().unwrap_or("") {
            "loaded" => assert!(loaded.insert(name), "duplicate live handle: {name}"),
            "unloaded" => assert!(loaded.remove(name), "release without handle: {name}"),
            "computing" | "computed" | "restoring" | "retained" => {
                assert!(loaded.contains(name), "operation without handle: {name}")
            }
            _ => {}
        }
    }
    assert!(loaded.is_empty(), "native handles leaked after request");
}
fn verify_traces(events: &[Value], count: usize, backend: Backend, tokens: usize) {
    verify_balanced_handles(events);
    for index in 0..count {
        assert!(
            events
                .iter()
                .any(|e| e["action"] == "computing" && e["layer"].as_u64() == Some(index as u64)),
            "missing layer trace {index}"
        );
    }
    for index in 0..count {
        let at_layer = |e: &&Value| e["layer"].as_u64() == Some(index as u64);
        let loads = events
            .iter()
            .filter(at_layer)
            .filter(|e| e["action"] == "loaded")
            .count();
        let computes = events
            .iter()
            .filter(at_layer)
            .filter(|e| e["action"] == "computed")
            .count();
        assert_eq!(
            computes, tokens,
            "completed execution count for layer {index}"
        );
        let retained = backend == Backend::Resident || (backend == Backend::Hybrid && index == 0);
        assert_eq!(
            loads,
            if retained { 1 } else { tokens },
            "resident handle reuse for layer {index}"
        );
    }
    assert!(events.iter().any(|e| e["action"] == "token"));
    assert!(events.iter().any(|e| e["action"] == "context"));
}
