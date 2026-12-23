use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use tauri::ipc::Channel;

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GenerateRequest {
    pub request_id: String,
    pub prompt: String,
    pub image_data_url: Option<String>,
    #[serde(default)]
    pub history: Vec<HistoryTurn>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HistoryTurn {
    pub user: String,
    pub assistant: String,
}

pub fn validate_request(request: &GenerateRequest) -> Result<(), String> {
    if !(8..=64).contains(&request.request_id.len())
        || !request
            .request_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("请求标识无效".into());
    }
    if request.prompt.trim().is_empty() || request.prompt.chars().count() > 8000 {
        return Err("问题为空或过长".into());
    }
    if let Some(image) = &request.image_data_url {
        if image.len() > 12 * 1024 * 1024
            || ![
                "data:image/png;base64,",
                "data:image/jpeg;base64,",
                "data:image/webp;base64,",
            ]
            .iter()
            .any(|p| image.starts_with(p))
        {
            return Err("图片格式或大小不符合要求".into());
        }
    }
    if request.history.len() > 6
        || request.history.iter().any(|h| {
            h.user.is_empty()
                || h.user.chars().count() > 8000
                || h.assistant.is_empty()
                || h.assistant.chars().count() > 40000
        })
    {
        return Err("历史对话格式不符合要求".into());
    }
    Ok(())
}

pub fn find_project_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|path| {
            path.join("config/resource-policy.json").is_file()
                && path.join("src/llava_mobile/desktop_bridge.py").is_file()
        })
        .map(Path::to_path_buf)
}

#[derive(Clone, Deserialize, Serialize, PartialEq, Debug)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RuntimeSelection {
    pub model_id: String,
    pub backend: String,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelOption {
    pub id: String,
    pub name: String,
    pub bytes: u64,
    pub installed: bool,
}
#[derive(Serialize)]
pub struct BackendOption {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeStatus {
    pub mode: &'static str,
    pub available: bool,
    pub busy: bool,
    pub model: &'static str,
    pub engine: &'static str,
    pub message: String,
    pub can_import: bool,
    pub can_monitor: bool,
    pub start_memory_mib: Option<u64>,
    pub stop_memory_mib: Option<u64>,
    pub selection: Option<RuntimeSelection>,
    pub models: Vec<ModelOption>,
    pub backends: Vec<BackendOption>,
}

struct Active {
    request_id: String,
    directory: PathBuf,
}

struct Shared {
    #[cfg(not(target_os = "android"))]
    root: Option<PathBuf>,
    preview: bool,
    active: Mutex<Option<Active>>,
    finished: Condvar,
    #[cfg(target_os = "android")]
    mobile_root: std::sync::OnceLock<PathBuf>,
    #[cfg(target_os = "android")]
    mobile_foreground: std::sync::atomic::AtomicBool,
}

#[derive(Clone)]
pub struct InferenceService(Arc<Shared>);

impl Default for InferenceService {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceService {
    pub fn new() -> Self {
        let preview =
            !cfg!(target_os = "windows") || std::env::var("LLAVA_UI_QA_MODE").as_deref() == Ok("1");
        #[cfg(not(target_os = "android"))]
        let root = if preview {
            None
        } else {
            std::env::var_os("LLAVA_PROJECT_ROOT")
                .map(PathBuf::from)
                .and_then(|p| find_project_root(&p))
                .or_else(|| {
                    std::env::current_exe()
                        .ok()
                        .and_then(|p| find_project_root(&p))
                })
        };
        Self(Arc::new(Shared {
            #[cfg(not(target_os = "android"))]
            root,
            preview,
            active: Mutex::new(None),
            finished: Condvar::new(),
            #[cfg(target_os = "android")]
            mobile_root: std::sync::OnceLock::new(),
            #[cfg(target_os = "android")]
            mobile_foreground: std::sync::atomic::AtomicBool::new(false),
        }))
    }

    pub fn status(&self) -> RuntimeStatus {
        let busy = self.0.active.lock().map(|a| a.is_some()).unwrap_or(true);
        #[cfg(target_os = "android")]
        {
            return crate::mobile::status(self.0.mobile_root.get(), busy);
        }
        #[cfg(not(target_os = "android"))]
        {
            let available = self.0.root.as_ref().is_some_and(|root| {
                [
                    ".venv/Scripts/python.exe",
                    "models/manifests/llava-text-xnnpack.json",
                    "models/manifests/llava-vision-fp32.json",
                ]
                .iter()
                .all(|name| root.join(name).is_file())
            });
            RuntimeStatus {
                mode: if self.0.preview {
                    "demo"
                } else if available {
                    "native"
                } else {
                    "unavailable"
                },
                available,
                busy,
                model: "LLaVA 1.5 7B",
                engine: "ExecuTorch · CPU",
                message: if self.0.preview {
                    if cfg!(target_os = "android") {
                        "QA 界面测试，手机推理尚未接入。"
                    } else {
                        "界面演示，不运行模型。"
                    }
                } else if available {
                    "使用本机模型。每次生成会加载模型，停止后释放。"
                } else {
                    "未找到模型环境，请从项目目录启动，或设置 LLAVA_PROJECT_ROOT。"
                }
                .into(),
                can_import: false,
                can_monitor: false,
                start_memory_mib: None,
                stop_memory_mib: None,
                selection: None,
                models: vec![],
                backends: vec![],
            }
        }
    }

    #[cfg(target_os = "android")]
    pub fn configure_mobile(&self, root: PathBuf) {
        let _ = self.0.mobile_root.set(root);
    }

    #[cfg(target_os = "android")]
    pub fn mobile_foreground(&self, foreground: bool) {
        self.0
            .mobile_foreground
            .store(foreground, std::sync::atomic::Ordering::SeqCst);
        if !foreground {
            self.cancel_current();
        }
    }

    #[cfg(target_os = "android")]
    pub fn begin_import(&self) -> Result<RuntimeSelection, String> {
        let mut active = self.0.active.lock().map_err(|_| "模型状态不可用")?;
        if !self
            .0
            .mobile_foreground
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err("请保持应用在前台；若仍无法启动，请重启应用。".into());
        }
        if active.is_some() {
            return Err("请等待当前任务结束".into());
        }
        let directory = self
            .0
            .mobile_root
            .get()
            .ok_or("模型目录未就绪")?
            .join("model-import");
        std::fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
        if directory.join("cancel").exists() {
            std::fs::remove_file(directory.join("cancel")).map_err(|e| e.to_string())?;
        }
        *active = Some(Active {
            request_id: "model-import".into(),
            directory,
        });
        Ok(crate::mobile::selection(
            self.0.mobile_root.get().map(|p| p.as_path()),
        ))
    }

    #[cfg(target_os = "android")]
    pub fn finish_import(&self) {
        self.finish("model-import");
    }

    pub fn select_runtime(&self, selection: RuntimeSelection) -> Result<RuntimeStatus, String> {
        #[cfg(target_os = "android")]
        {
            let active = self.0.active.lock().map_err(|_| "模型状态不可用")?;
            if active.is_some() {
                return Err("请等待当前任务结束".into());
            }
            let root = self.0.mobile_root.get().ok_or("模型目录未就绪")?;
            crate::mobile::save_selection(root, &selection)?;
            drop(active);
            Ok(self.status())
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = selection;
            Err("此版本的桌面端使用固定推理后端".into())
        }
    }

    pub fn cancel_current(&self) {
        if let Ok(active) = self.0.active.lock() {
            if let Some(job) = active.as_ref() {
                let _ = std::fs::write(job.directory.join("cancel"), b"cancel");
            }
        }
    }

    fn finish(&self, request_id: &str) {
        if let Ok(mut active) = self.0.active.lock() {
            if active
                .as_ref()
                .is_some_and(|job| job.request_id == request_id)
            {
                *active = None;
                self.0.finished.notify_all();
            }
        }
    }

    fn cancel_and_wait(&self, request_id: &str) -> Result<(), String> {
        let active = self.0.active.lock().map_err(|_| "模型状态不可用")?;
        if let Some(job) = active.as_ref().filter(|job| job.request_id == request_id) {
            std::fs::write(job.directory.join("cancel"), b"cancel")
                .map_err(|_| "无法发送停止请求")?;
        } else {
            return Ok(());
        }
        let (active, _) = self
            .0
            .finished
            .wait_timeout_while(active, Duration::from_secs(12), |a| {
                a.as_ref().is_some_and(|job| job.request_id == request_id)
            })
            .map_err(|_| "模型状态不可用")?;
        if active
            .as_ref()
            .is_some_and(|job| job.request_id == request_id)
        {
            Err("模型仍在清理，请稍后重试。".into())
        } else {
            Ok(())
        }
    }

    fn start(
        &self,
        request: GenerateRequest,
        on_event: Channel<serde_json::Value>,
    ) -> Result<(), String> {
        validate_request(&request)?;
        if !self.status().available || (self.0.preview && !cfg!(target_os = "android")) {
            return Err(self.status().message);
        }
        #[cfg(not(target_os = "android"))]
        let root = self.0.root.clone().ok_or("未找到模型环境")?;
        #[cfg(target_os = "android")]
        let root = self.0.mobile_root.get().cloned().ok_or("模型目录未就绪")?;
        let mut active = self.0.active.lock().map_err(|_| "模型状态不可用")?;
        #[cfg(target_os = "android")]
        if !self
            .0
            .mobile_foreground
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err("请保持应用在前台；若仍无法启动，请重启应用。".into());
        }
        if active.is_some() {
            return Err("上一个模型任务尚未结束，请稍后重试。".into());
        }
        let parent = root.join(if cfg!(target_os = "android") {
            "requests"
        } else {
            ".dev/ui-requests"
        });
        std::fs::create_dir_all(&parent).map_err(|_| "无法创建请求目录")?;
        let directory = parent.join(&request.request_id);
        std::fs::create_dir(&directory).map_err(|_| "请求已存在或目录不可写")?;
        #[cfg(target_os = "android")]
        std::fs::write(
            directory.join("selection.json"),
            serde_json::to_vec(&crate::mobile::selection(Some(&root)))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let bytes = serde_json::to_vec(&request).map_err(|_| "请求序列化失败")?;
        if bytes.len() > 16 * 1024 * 1024 {
            return Err("请求数据过大".into());
        }
        std::fs::write(directory.join("request.json"), bytes).map_err(|_| "无法保存请求")?;
        let request_id = request.request_id.clone();
        *active = Some(Active {
            request_id: request_id.clone(),
            directory: directory.clone(),
        });
        drop(active);
        let service = self.clone();
        let failed_id = request_id.clone();
        if let Err(error) = std::thread::Builder::new().name("llava-inference".into()).spawn(move || {
            let result = run_bridge(&root, &directory, &request_id, &on_event);
            service.finish(&request_id);
            match result {
                Ok(Some(event)) => { let _ = on_event.send(event); }
                Ok(None) => {}
                Err(message) => { let _ = on_event.send(serde_json::json!({"type":"error","requestId":request_id,"message":message,"code":"bridge_failed"})); }
            }
        }) {
            self.finish(&failed_id);
            return Err(format!("无法创建模型任务：{error}"));
        }
        Ok(())
    }
}

#[cfg(target_os = "windows")]
fn run_bridge(
    root: &Path,
    directory: &Path,
    request_id: &str,
    channel: &Channel<serde_json::Value>,
) -> Result<Option<serde_json::Value>, String> {
    use std::io::{BufRead, BufReader};
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let mut creation = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let mut exit = creation;
    let mut kernel = creation;
    let mut user = creation;
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut creation,
            &mut exit,
            &mut kernel,
            &mut user,
        )
    };
    if ok == 0 {
        return Err("无法建立父进程保护".into());
    }
    let ticks = ((creation.dwHighDateTime as u64) << 32) | creation.dwLowDateTime as u64;
    let created = ticks as f64 / 10_000_000.0 - 11_644_473_600.0;
    let stderr = std::fs::File::create(directory.join("bridge-stderr.log"))
        .map_err(|_| "无法创建诊断记录")?;
    let mut child = Command::new(root.join(".venv/Scripts/python.exe"))
        .args(["-u", "-m", "llava_mobile.desktop_bridge", "--request"])
        .arg(directory.join("request.json"))
        .arg("--parent-pid")
        .arg(std::process::id().to_string())
        .arg("--parent-created")
        .arg(created.to_string())
        .env("LLAVA_PROJECT_ROOT", root)
        .env("PYTHONPATH", root.join("src"))
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("TEMP", directory)
        .env("TMP", directory)
        .creation_flags(0x08000000)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|_| "无法启动 Python 模型环境")?;
    let stdout = child.stdout.take().ok_or("模型事件流不可用")?;
    let mut reader = BufReader::new(stdout);
    let mut terminal = None;
    let mut cancelled_for_channel = false;
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => {
                let _ = std::fs::write(directory.join("cancel"), b"cancel");
                break;
            }
        }
        if line.len() > 1024 * 1024 {
            let _ = std::fs::write(directory.join("cancel"), b"cancel");
            continue;
        }
        let Ok(event) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        if event.get("requestId").and_then(|v| v.as_str()) != Some(request_id) {
            continue;
        }
        let kind = event.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ["complete", "error", "cancelled"].contains(&kind) {
            terminal = Some(event);
        } else if ["phase", "text"].contains(&kind) && channel.send(event).is_err() {
            cancelled_for_channel = true;
            let _ = std::fs::write(directory.join("cancel"), b"cancel");
        }
    }
    let status = child.wait().map_err(|_| "模型任务清理失败")?;
    // Terminal events are sent only after the Python supervisor has exited and
    // released the Job/lock. A new request cannot overlap its teardown.
    if let Some(event) = terminal {
        Ok(Some(event))
    } else if cancelled_for_channel {
        Ok(None)
    } else {
        Err(format!("模型进程意外结束（{status}），请检查本机环境。"))
    }
}

#[cfg(target_os = "android")]
fn run_bridge(
    root: &Path,
    directory: &Path,
    request_id: &str,
    channel: &Channel<serde_json::Value>,
) -> Result<Option<serde_json::Value>, String> {
    crate::mobile::run(root, directory, request_id, channel).map(Some)
}

#[cfg(not(any(target_os = "windows", target_os = "android")))]
fn run_bridge(
    _root: &Path,
    _directory: &Path,
    _request_id: &str,
    _channel: &Channel<serde_json::Value>,
) -> Result<Option<serde_json::Value>, String> {
    Err("此平台尚未接入本机推理".into())
}

#[tauri::command]
pub fn get_runtime_status(service: tauri::State<'_, InferenceService>) -> RuntimeStatus {
    service.status()
}

#[tauri::command]
pub fn set_runtime_selection(
    selection: RuntimeSelection,
    service: tauri::State<'_, InferenceService>,
) -> Result<RuntimeStatus, String> {
    service.select_runtime(selection)
}

#[tauri::command]
pub fn start_generation(
    request: GenerateRequest,
    on_event: Channel<serde_json::Value>,
    service: tauri::State<'_, InferenceService>,
) -> Result<(), String> {
    service.start(request, on_event)
}

#[tauri::command]
pub async fn cancel_generation(
    request_id: String,
    service: tauri::State<'_, InferenceService>,
) -> Result<(), String> {
    let owned = service.inner().clone();
    tauri::async_runtime::spawn_blocking(move || owned.cancel_and_wait(&request_id))
        .await
        .map_err(|_| "停止任务失败".to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn valid_request_and_unsafe_request_ids() {
        let mut request = GenerateRequest {
            request_id: "request-012345".into(),
            prompt: "hello".into(),
            image_data_url: None,
            history: vec![],
        };
        assert!(validate_request(&request).is_ok());
        request.request_id = "../../outside".into();
        assert!(validate_request(&request).is_err());
    }
    #[test]
    fn blank_prompt_and_non_image_payload_are_rejected() {
        let mut request = GenerateRequest {
            request_id: "request-012345".into(),
            prompt: " ".into(),
            image_data_url: None,
            history: vec![],
        };
        assert!(validate_request(&request).is_err());
        request.prompt = "hello".into();
        request.image_data_url = Some("data:text/html;base64,AA==".into());
        assert!(validate_request(&request).is_err());
    }
    #[test]
    fn root_discovery_requires_both_project_markers() {
        let root = std::env::temp_dir().join(format!("llava-root-test-{}", std::process::id()));
        std::fs::create_dir_all(root.join("config")).unwrap();
        std::fs::create_dir_all(root.join("src/llava_mobile")).unwrap();
        std::fs::write(root.join("config/resource-policy.json"), "{}").unwrap();
        assert_ne!(
            find_project_root(&root.join("dist/chat-ui")),
            Some(root.clone())
        );
        std::fs::write(root.join("src/llava_mobile/desktop_bridge.py"), "# fixture").unwrap();
        assert_eq!(
            find_project_root(&root.join("dist/chat-ui")),
            Some(root.clone())
        );
        std::fs::remove_file(root.join("src/llava_mobile/desktop_bridge.py")).unwrap();
    }
}
