use serde::Serialize;
use std::path::PathBuf;
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};
pub mod inference;
#[cfg(target_os = "android")]
mod mobile;
#[cfg(any(target_os = "android", test))]
mod telemetry;

// Keep the public IPC names stable on every platform.
#[cfg(not(target_os = "android"))]
mod mobile {
    #[tauri::command]
    pub fn import_model() -> Result<(), String> {
        Err("仅 Android 需要导入模型".into())
    }
    #[tauri::command]
    pub fn cancel_model_import() {}
    #[tauri::command]
    pub fn get_runtime_telemetry() -> Result<serde_json::Value, String> {
        Err("此平台暂不提供运行监控".into())
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AppInfo {
    version: &'static str,
    platform: &'static str,
    data_directory: String,
    mode: &'static str,
}

#[tauri::command]
fn get_app_info(info: tauri::State<'_, AppInfo>) -> AppInfo {
    info.inner().clone()
}

fn data_directory(app: &tauri::App) -> Result<PathBuf, Box<dyn std::error::Error>> {
    #[cfg(desktop)]
    {
        let _ = app;
        if let Some(path) = std::env::var_os("LLAVA_UI_DATA_DIR") {
            return Ok(PathBuf::from(path));
        }
        // Portable desktop build: avoid moving the project's WebView data back to C:.
        Ok(std::env::current_exe()?
            .parent()
            .ok_or("missing executable directory")?
            .join("llava-data"))
    }
    #[cfg(mobile)]
    Ok(app.path().app_data_dir()?)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default();
    #[cfg(target_os = "android")]
    let builder = builder.plugin(mobile::init());
    builder
        .manage(inference::InferenceService::new())
        .invoke_handler(tauri::generate_handler![
            get_app_info,
            inference::get_runtime_status,
            inference::set_runtime_selection,
            inference::start_generation,
            inference::cancel_generation,
            mobile::import_model,
            mobile::cancel_model_import,
            mobile::get_runtime_telemetry
        ])
        .on_page_load(|webview, payload| {
            if matches!(payload.event(), tauri::webview::PageLoadEvent::Started) {
                webview
                    .state::<inference::InferenceService>()
                    .cancel_current();
            }
        })
        .setup(|app| {
            let data = data_directory(app)?;
            std::fs::create_dir_all(&data)?;
            #[cfg(target_os = "android")]
            app.state::<inference::InferenceService>()
                .configure_mobile(data.join("files"));
            app.manage(AppInfo {
                version: env!("CARGO_PKG_VERSION"),
                platform: std::env::consts::OS,
                data_directory: data.to_string_lossy().into_owned(),
                mode: if app.state::<inference::InferenceService>().status().mode == "demo" {
                    "ui-preview"
                } else if cfg!(target_os = "android") {
                    "android-inference"
                } else {
                    "desktop-inference"
                },
            });
            let builder =
                WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                    .title("LLaVA")
                    .on_navigation(|url| {
                        matches!(url.host_str(), Some("tauri.localhost"))
                            || (cfg!(debug_assertions)
                                && url.host_str() == Some("127.0.0.1")
                                && url.port() == Some(1420))
                            || url.scheme() == "tauri"
                    });
            #[cfg(desktop)]
            let builder = builder
                .inner_size(1280.0, 860.0)
                .min_inner_size(360.0, 560.0)
                .resizable(true)
                .center()
                .data_directory(data.join("webview"))
                .disable_drag_drop_handler()
                .enable_clipboard_access();
            builder.build()?;
            #[cfg(target_os = "android")]
            mobile::watch(app.handle().clone());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("unable to start LLaVA chat")
        .run(|app, event| {
            if matches!(
                event,
                tauri::RunEvent::Exit | tauri::RunEvent::ExitRequested { .. }
            ) {
                app.state::<inference::InferenceService>().cancel_current();
            }
        });
}
