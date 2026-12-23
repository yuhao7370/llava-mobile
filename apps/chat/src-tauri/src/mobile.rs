use crate::inference::{
    BackendOption, GenerateRequest, InferenceService, ModelOption, RuntimeSelection, RuntimeStatus,
};
use crate::telemetry::{self, Monitor};
use llava_mobile_core::{Backend, Catalog, engine, prompt::Turn};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
};

static MONITOR: LazyLock<Mutex<Monitor>> = LazyLock::new(|| Mutex::new(Monitor::default()));
use tauri::{
    Manager,
    ipc::Channel,
    plugin::{Builder, PluginHandle, TauriPlugin},
};

const MODELS: [&str; 2] = [
    include_str!("../mobile-qwen.json"),
    include_str!("../mobile-model.json"),
];
fn catalogs() -> Vec<Catalog> {
    MODELS
        .iter()
        .map(|s| Catalog::parse(s).expect("validated packaged catalog"))
        .collect()
}
fn selected_catalog(id: &str) -> Result<Catalog, String> {
    catalogs()
        .into_iter()
        .find(|c| c.id == id)
        .ok_or("未知模型".into())
}
fn backend(selection: &RuntimeSelection) -> Result<Backend, String> {
    let b =
        serde_json::from_value::<Backend>(json!(selection.backend)).map_err(|_| "未知推理模式")?;
    if !selected_catalog(&selection.model_id)?.supports(b) {
        return Err("模型不支持此模式".into());
    }
    Ok(b)
}
pub fn selection(root: Option<&Path>) -> RuntimeSelection {
    root.and_then(|r| std::fs::read(r.join("runtime-selection.json")).ok())
        .and_then(|b| serde_json::from_slice::<RuntimeSelection>(&b).ok())
        .filter(|s| backend(s).is_ok())
        .unwrap_or_else(|| RuntimeSelection {
            model_id: catalogs()[0].id.clone(),
            backend: "compact".into(),
        })
}
pub fn save_selection(root: &Path, selected: &RuntimeSelection) -> Result<(), String> {
    backend(selected)?;
    std::fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let temp = root.join("runtime-selection.tmp");
    std::fs::write(
        &temp,
        serde_json::to_vec(selected).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    std::fs::rename(temp, root.join("runtime-selection.json")).map_err(|e| e.to_string())
}
fn model_path(root: &Path, catalog: &Catalog) -> PathBuf {
    root.join("models").join(&catalog.id)
}
fn installed(root: &Path, catalog: &Catalog) -> bool {
    let model = model_path(root, catalog);
    std::fs::read_to_string(model.join("installed.json")).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .is_some_and(|v| {
            v["fingerprint"].as_str() == Some(&catalog.fingerprint) ||
            // v0.4 imported these exact pinned files; only scheduler metadata changed.
            (catalog.id == "llava-1.5-7b-0f3bb08bb85fa8c5" && v["fingerprint"].as_str() == Some("77511bd4dff53f2907cc5fd40fbc634d60409e329f160d06658d267eef32f7ec"))
        }) && catalog.files.iter().all(|f| std::fs::metadata(model.join(&f.path)).is_ok_and(|m| m.is_file() && m.len() == f.bytes))
}
fn minimum_mib(catalog: &Catalog, mode: Backend) -> u64 {
    match (catalog.is_qwen(), mode) {
        (true, Backend::Compact) => 1536,
        (true, Backend::Hybrid) => 4096,
        (true, Backend::Resident) => 5120,
        (false, Backend::Compact) => 2048,
        (false, Backend::Hybrid) => 6144,
        (false, Backend::Resident) => 10240,
    }
}
pub fn status(root: Option<&PathBuf>, busy: bool) -> RuntimeStatus {
    let selected = selection(root.map(|p| p.as_path()));
    let catalog = selected_catalog(&selected.model_id).unwrap();
    let available = root.is_some_and(|r| installed(r, &catalog));
    RuntimeStatus {
        mode: if available { "native" } else { "unavailable" },
        available,
        busy,
        model: if catalog.is_qwen() {
            "Qwen3.5 0.8B"
        } else {
            "LLaVA 1.5 7B"
        },
        engine: "ExecuTorch · CPU",
        can_import: true,
        can_monitor: true,
        start_memory_mib: Some(minimum_mib(&catalog, backend(&selected).unwrap())),
        stop_memory_mib: Some(if selected.backend == "compact" {
            512
        } else {
            1024
        }),
        message: if available {
            if selected.backend == "compact" {
                "按层加载，内存更省，回复较慢。"
            } else {
                "模型已就绪，离线运行。"
            }
            .into()
        } else {
            format!(
                "导入所选模型文件夹，需 {:.1} GB 存储空间。",
                catalog.total_bytes as f64 / 1_000_000_000.0
            )
        },
        selection: Some(selected),
        models: catalogs()
            .into_iter()
            .map(|c| ModelOption {
                id: c.id.clone(),
                name: if c.is_qwen() {
                    "Qwen3.5 0.8B"
                } else {
                    "LLaVA 1.5 7B"
                }
                .into(),
                bytes: c.total_bytes,
                installed: root.is_some_and(|r| installed(r, &c)),
            })
            .collect(),
        backends: vec![
            BackendOption {
                id: "compact",
                name: "省内存",
                description: "逐层加载",
            },
            BackendOption {
                id: "hybrid",
                name: "平衡",
                description: "保留部分层",
            },
            BackendOption {
                id: "resident",
                name: "标准",
                description: "全部常驻，回复更快",
            },
        ],
    }
}
struct MobilePlugin(PluginHandle<tauri::Wry>);
pub fn init() -> TauriPlugin<tauri::Wry> {
    Builder::new("llava-model")
        .setup(|app, api| {
            let handle = api.register_android_plugin("dev.llava.localchat.qa", "ModelPlugin")?;
            app.manage(MobilePlugin(handle));
            Ok(())
        })
        .build()
}
pub fn watch(app: tauri::AppHandle) {
    tauri::async_runtime::spawn(async move {
        let service = app.state::<InferenceService>().inner().clone();
        let events: Channel<Value> = Channel::new(move |body| {
            if let Ok(event) = body.deserialize::<Value>() {
                service.mobile_foreground(event["stopped"].as_bool() == Some(false));
            }
            Ok(())
        });
        let result: Result<Value, _> = app
            .state::<MobilePlugin>()
            .0
            .run_mobile_plugin_async("watch", json!({"events":events}))
            .await;
        if let Err(e) = result {
            eprintln!("Android lifecycle registration failed: {e}");
        }
    });
}

#[tauri::command]
pub async fn import_model(
    app: tauri::AppHandle,
    on_event: Channel<Value>,
    service: tauri::State<'_, InferenceService>,
) -> Result<(), String> {
    let selected = service.begin_import()?;
    if let Ok(mut monitor) = MONITOR.lock() {
        monitor.begin("model-import");
        monitor.configure(&selected.model_id, &selected.backend, 0);
        monitor.observe(&json!({"type":"phase","phase":"importing"}));
    }
    let result: Result<Value, _> = app
        .state::<MobilePlugin>()
        .0
        .run_mobile_plugin_async(
            "importModel",
            json!({"events":on_event,"catalogId":selected.model_id}),
        )
        .await;
    if let Ok(mut monitor) = MONITOR.lock() {
        let message = result.as_ref().err().map(|e| e.to_string());
        monitor.finish(
            match &result {
                Ok(v) if v["cancelled"].as_bool() == Some(true) => "cancelled",
                Ok(_) => "complete",
                Err(_) => "error",
            },
            message.as_deref(),
        );
    }
    service.finish_import();
    result.map(|_| ()).map_err(|e| e.to_string())
}
#[tauri::command]
pub async fn cancel_model_import(app: tauri::AppHandle) -> Result<(), String> {
    let result: Result<Value, _> = app
        .state::<MobilePlugin>()
        .0
        .run_mobile_plugin_async("cancelImport", json!({}))
        .await;
    result.map(|_| ()).map_err(|e| e.to_string())
}

fn available_memory() -> Result<u64, String> {
    let info = std::fs::read_to_string("/proc/meminfo").map_err(|_| "无法读取系统内存状态")?;
    info.lines()
        .find_map(|line| {
            line.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .map(|kib| kib * 1024)
        .ok_or("无法读取可用内存".into())
}
pub fn run(
    root: &Path,
    directory: &Path,
    id: &str,
    channel: &Channel<Value>,
) -> Result<Value, String> {
    if let Ok(mut monitor) = MONITOR.lock() {
        monitor.begin(id);
    }
    let emit = |mut event: Value| {
        if let Ok(mut monitor) = MONITOR.lock() {
            monitor.observe(&event);
        }
        // Layer events stay native; the expanded panel polls a bounded snapshot.
        // Do not stream thousands of diagnostic events into the chat reducer.
        if event["type"] == "trace" {
            return;
        }
        event["requestId"] = json!(id);
        if channel.send(event).is_err() {
            let _ = std::fs::write(directory.join("cancel"), b"cancel");
        }
    };
    emit(json!({"type":"phase","phase":"preparing"}));
    let result = (|| {
        let selected: RuntimeSelection = serde_json::from_slice(
            &std::fs::read(directory.join("selection.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let catalog = selected_catalog(&selected.model_id)?;
        let mode = backend(&selected)?;
        if let Ok(mut monitor) = MONITOR.lock() {
            monitor.configure(&catalog.model_id, &selected.backend, catalog.layer_count);
        }
        // Compact host peaks: Qwen ~832 MiB, 7B ~1409 MiB. This guard is
        // advisory; checkpoints cannot interrupt a running native kernel.
        let reserve_mib = if mode == Backend::Compact { 512 } else { 1024 };
        let checkpoint = || {
            if directory.join("cancel").exists() {
                return Err("cancelled".into());
            }
            if available_memory()? < reserve_mib * 1024 * 1024 {
                return Err(format!(
                    "可用内存低于 {reserve_mib} MiB，已停止生成并释放模型。"
                ));
            }
            Ok(())
        };
        checkpoint()?;
        // Conservative guards, not measured Android peak guarantees.
        let minimum = minimum_mib(&catalog, mode);
        if available_memory()? < minimum * 1024 * 1024 {
            return Err(format!(
                "此模式需要至少 {minimum} MiB 可用内存，请尝试省内存模式或关闭其他应用。"
            ));
        }
        if !installed(root, &catalog) {
            return Err("模型不完整，请重新导入。".into());
        }
        let request: GenerateRequest = serde_json::from_slice(
            &std::fs::read(directory.join("request.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let history = request
            .history
            .iter()
            .map(|h| Turn {
                user: h.user.clone(),
                assistant: h.assistant.clone(),
            })
            .collect::<Vec<_>>();
        engine::generate_with_backend(
            &model_path(root, &catalog),
            &catalog,
            mode,
            &request.prompt,
            &history,
            request.image_data_url.as_deref(),
            &checkpoint,
            &emit,
        )
    })();
    // Keep metrics for the report without retaining another image/prompt copy.
    let _ = std::fs::remove_file(directory.join("request.json"));
    let mut event = match result {
        Ok(value) => value,
        Err(message) if message == "cancelled" => json!({"type":"cancelled"}),
        Err(message) => json!({"type":"error","message":message,"code":"android_native_failed"}),
    };
    event["requestId"] = json!(id);
    if let Ok(mut monitor) = MONITOR.lock() {
        monitor.finish(
            event["type"].as_str().unwrap_or("error"),
            event["message"].as_str(),
        );
    }
    let mut record = event.clone();
    if let Ok(monitor) = MONITOR.lock() {
        record["runtimeTrace"] = json!(monitor.snapshot());
    }
    record.as_object_mut().unwrap().remove("text");
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        record["processVmHwmKiB"] = json!(status.lines().find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        }));
    }
    let _ = std::fs::write(
        directory.join("result.json"),
        serde_json::to_vec_pretty(&record).unwrap(),
    );
    Ok(event)
}

#[tauri::command]
pub fn get_runtime_telemetry() -> Result<Value, String> {
    let snapshot = MONITOR.lock().map_err(|_| "运行状态暂不可用")?.snapshot();
    Ok(json!({"memory":telemetry::memory_snapshot(),"run":snapshot}))
}
