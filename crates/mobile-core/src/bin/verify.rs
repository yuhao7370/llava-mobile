use base64::Engine;
use llava_mobile_core::{
    Catalog, image_input,
    prompt::{self, Turn},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Fixture {
    catalog: String,
    tokenizer: String,
    prompts: Vec<Prompt>,
    images: Vec<Image>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Prompt {
    prompt: String,
    image: bool,
    history: Vec<Turn>,
    ids: Vec<u32>,
    rendered: String,
    history_used: usize,
}
#[derive(Deserialize)]
struct Image {
    path: String,
    rgb: String,
    pixels: String,
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: Fixture = serde_json::from_slice(&std::fs::read(
        std::env::args().nth(1).ok_or("expected fixture path")?,
    )?)?;
    let catalog = Catalog::parse(&std::fs::read_to_string(fixture.catalog)?)?;
    let tokenizer = prompt::load_tokenizer(std::path::Path::new(&fixture.tokenizer))?;
    for (i, case) in fixture.prompts.iter().enumerate() {
        let actual = prompt::prepare(
            &tokenizer,
            &catalog,
            &case.prompt,
            &case.history,
            case.image,
        )?;
        assert_eq!(actual.rendered, case.rendered, "prompt {i} template");
        assert_eq!(
            actual.history_used, case.history_used,
            "prompt {i} history budget"
        );
        assert!(
            actual.ids == case.ids,
            "prompt {i} tokens: {} vs {} tokens; first difference {:?}",
            actual.ids.len(),
            case.ids.len(),
            actual.ids.iter().zip(&case.ids).position(|(a, b)| a != b)
        );
    }
    assert!(prompt::prepare(&tokenizer, &catalog, &"long ".repeat(2000), &[], false).is_err());
    assert!(prompt::prepare(&tokenizer, &catalog, "<image>", &[], true).is_err());
    for case in &fixture.images {
        let data = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(std::fs::read(&case.path)?)
        );
        let actual = image_input::canonical(&image_input::decode(&data)?);
        assert_eq!(hash(actual.as_raw()), case.rgb, "{} RGB", case.path);
        let pixels: Vec<u8> = image_input::normalize(&actual)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(hash(&pixels), case.pixels, "{} normalized", case.path);
    }
    assert!(image_input::decode("data:text/html;base64,AA==").is_err());
    assert!(llava_mobile_core::safe_path(std::path::Path::new("models"), "../outside").is_err());
    println!(
        "PASS: {} HF prompts + {} Pillow images (exact RGB and normalized FP32), overflow, extra image marker, MIME and path rejection",
        fixture.prompts.len(),
        fixture.images.len()
    );
    Ok(())
}
