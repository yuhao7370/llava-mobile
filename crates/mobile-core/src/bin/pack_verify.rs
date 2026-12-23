//! Host validation of exactly the Rust/C++ code used by the APK.
use base64::Engine;
use llava_mobile_core::{Backend, Catalog, engine, qwen};
use serde_json::{Value, json};
use std::{cell::Cell, path::PathBuf};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(args.get(1).ok_or("model path")?);
    let fixtures = PathBuf::from(args.get(2).ok_or("fixture path")?);
    let mode: Backend =
        serde_json::from_value(json!(args.get(3).ok_or("backend")?)).map_err(|e| e.to_string())?;
    let mut catalog = Catalog::parse(
        &std::fs::read_to_string(root.join("mobile-model.json")).map_err(|e| e.to_string())?,
    )?;
    catalog.max_new_tokens = 12;
    if !catalog.is_qwen() {
        catalog.max_new_tokens = 6;
        let image = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD
                .encode(std::fs::read(&fixtures).map_err(|e| e.to_string())?)
        );
        let result = engine::generate_with_backend(
            &root,
            &catalog,
            mode,
            "Describe the image in one short sentence.",
            &[],
            Some(&image),
            &|| Ok(()),
            &|_| {},
        )?;
        if result["metrics"]["generatedTokenIds"] != json!([319, 9307, 975, 23261, 263, 19437]) {
            return Err(format!("llava_real_weight_mismatch: {result}"));
        }
        println!(
            "{}",
            json!({"passed":true,"model":"llava","backend":mode,"result":result})
        );
        return Ok(());
    }
    let cases: Vec<Value> = serde_json::from_slice(
        &std::fs::read(fixtures.join("cases.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let tokenizer = tokenizers::Tokenizer::from_file(root.join("processor/tokenizer.json"))
        .map_err(|e| e.to_string())?;
    let mut results = vec![];
    for case in &cases {
        let question = case["prompt"].as_str().ok_or("prompt")?;
        let image = case["image"]
            .as_str()
            .map(|path| {
                std::fs::read(path).map(|b| {
                    format!(
                        "data:image/png;base64,{}",
                        base64::engine::general_purpose::STANDARD.encode(b)
                    )
                })
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        let prepared = qwen::prepare(&tokenizer, &catalog, question, &[], image.is_some())?;
        if json!(prepared.ids) != case["inputIds"] {
            return Err(format!("tokenizer_mismatch {}", case["id"]));
        }
        let positions = qwen::positions(&prepared.ids, catalog.image_token_id);
        let xyz: Vec<_> = positions.iter().map(|p| &p[1..]).collect();
        if json!(xyz) != case["positions"] {
            return Err("mrope_mismatch".into());
        }
        if let Some(data) = &image {
            let expected = std::fs::read(
                fixtures.join(format!("{}-pixels.f32", case["id"].as_str().unwrap())),
            )
            .map_err(|e| e.to_string())?;
            let actual = qwen::pixels(data)?;
            let max = actual
                .iter()
                .zip(expected.chunks_exact(4))
                .map(|(&a, b)| (a - f32::from_le_bytes(b.try_into().unwrap())).abs())
                .fold(0f32, f32::max);
            if actual.len() * 4 != expected.len() || max > 2e-6 {
                return Err(format!("pixels_mismatch {max}"));
            }
        }
        let result = engine::generate_with_backend(
            &root,
            &catalog,
            mode,
            question,
            &[],
            image.as_deref(),
            &|| Ok(()),
            &|_| {},
        )?;
        let expected: Vec<_> = case["generatedIds"]
            .as_array()
            .unwrap()
            .iter()
            .scan(false, |done, v| {
                if *done {
                    None
                } else {
                    *done = catalog.is_eos(v.as_u64().unwrap() as u32);
                    Some(v.clone())
                }
            })
            .collect();
        if result["metrics"]["generatedTokenIds"] != json!(expected) {
            return Err(format!("greedy_mismatch {}: {}", case["id"], result));
        }
        println!("{}", json!({"case":case["id"],"result":result}));
        results.push(result);
    }
    // Cancellation while entering the decoder must drop mappings/workspaces.
    let calls = Cell::new(0);
    let cancelled = engine::generate_with_backend(
        &root,
        &catalog,
        mode,
        "2+3等于多少？只写答案。",
        &[],
        None,
        &|| {
            calls.set(calls.get() + 1);
            if calls.get() > 8 {
                Err("cancelled".into())
            } else {
                Ok(())
            }
        },
        &|_| {},
    );
    if cancelled.err().as_deref() != Some("cancelled") {
        return Err("cancellation_not_observed".into());
    }
    let result = engine::generate_with_backend(
        &root,
        &catalog,
        mode,
        cases[0]["prompt"].as_str().unwrap(),
        &[],
        None,
        &|| Ok(()),
        &|_| {},
    )?;
    if result["metrics"]["generatedTokenIds"] != results[0]["metrics"]["generatedTokenIds"] {
        return Err("restart_mismatch".into());
    }
    println!(
        "{}",
        json!({"passed":true,"backend":mode,"cases":cases.len(),"preprocessing":true,"cancelAndRestart":true})
    );
    Ok(())
}
