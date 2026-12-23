//! Bounded, in-memory diagnostics. No prompts, images or generated text are kept.
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::VecDeque, time::Instant};

const LOG_LIMIT: usize = 64;

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LayerState {
    pub index: usize,
    pub state: String,
    pub loads: u64,
    pub executions: u64,
    pub loaded: bool,
}
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceEntry {
    pub sequence: u64,
    pub elapsed_ms: u64,
    pub action: String,
    pub component: String,
    pub layer: Option<usize>,
}
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunSnapshot {
    pub request_id: Option<String>,
    pub model: Option<String>,
    pub backend: Option<String>,
    pub status: String,
    pub message: Option<String>,
    pub phase: String,
    pub action: Option<String>,
    pub component: Option<String>,
    pub current_layer: Option<usize>,
    pub current: Option<u64>,
    pub total: Option<u64>,
    pub input_tokens: u64,
    pub generated_tokens: u64,
    pub max_new_tokens: u64,
    pub elapsed_ms: u64,
    pub layers: Vec<LayerState>,
    pub loaded_components: Vec<String>,
    pub entries: VecDeque<TraceEntry>,
}
pub struct Monitor {
    snapshot: RunSnapshot,
    started: Option<Instant>,
    sequence: u64,
}
impl Default for Monitor {
    fn default() -> Self {
        Self {
            snapshot: RunSnapshot {
                request_id: None,
                model: None,
                backend: None,
                status: "idle".into(),
                message: None,
                phase: "idle".into(),
                action: None,
                component: None,
                current_layer: None,
                current: None,
                total: None,
                input_tokens: 0,
                generated_tokens: 0,
                max_new_tokens: 0,
                elapsed_ms: 0,
                layers: vec![],
                loaded_components: vec![],
                entries: VecDeque::new(),
            },
            started: None,
            sequence: 0,
        }
    }
}
impl Monitor {
    pub fn begin(&mut self, id: &str) {
        *self = Self::default();
        self.started = Some(Instant::now());
        self.snapshot.request_id = Some(id.into());
        self.snapshot.status = "running".into();
        self.snapshot.phase = "preparing".into();
    }
    pub fn configure(&mut self, model: &str, backend: &str, layers: usize) {
        self.snapshot.model = Some(model.into());
        self.snapshot.backend = Some(backend.into());
        self.snapshot.layers = (0..layers.min(64))
            .map(|index| LayerState {
                index,
                state: "waiting".into(),
                loads: 0,
                executions: 0,
                loaded: false,
            })
            .collect();
    }
    fn elapsed(&self) -> u64 {
        self.started
            .map_or(self.snapshot.elapsed_ms, |s| s.elapsed().as_millis() as u64)
    }
    pub fn observe(&mut self, event: &Value) {
        if self.snapshot.status != "running" {
            return;
        }
        if event["type"] == "phase" {
            self.snapshot.phase = event["phase"].as_str().unwrap_or("preparing").into();
            self.snapshot.current = None;
            self.snapshot.total = None;
            self.snapshot.action = None;
            self.snapshot.component = None;
            self.snapshot.current_layer = None;
            return;
        }
        if event["type"] != "trace" {
            return;
        }
        let action = event["action"].as_str().unwrap_or("");
        match action {
            "context" => {
                self.snapshot.input_tokens = event["inputTokens"].as_u64().unwrap_or(0);
                self.snapshot.max_new_tokens = event["maxNewTokens"].as_u64().unwrap_or(0);
                return;
            }
            "token" => {
                self.snapshot.generated_tokens = event["generatedTokens"].as_u64().unwrap_or(0);
                return;
            }
            "progress" => {
                self.snapshot.current = event["current"].as_u64();
                self.snapshot.total = event["total"].as_u64();
                return;
            }
            "loading" | "loaded" | "restoring" | "computing" | "computed" | "retained"
            | "unloaded" => {}
            _ => return,
        }
        let component = event["component"].as_str().unwrap_or("").to_string();
        if component.is_empty() || component.len() > 64 {
            return;
        }
        let index = event["layer"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok());
        self.snapshot.action = Some(action.into());
        self.snapshot.component = Some(component.clone());
        self.snapshot.current_layer = index;
        if action != "retained" && action != "unloaded" {
            self.snapshot.current = None;
            self.snapshot.total = None;
        }
        if let Some(layer) = index.and_then(|i| self.snapshot.layers.get_mut(i)) {
            layer.state = action.into();
            if action == "loaded" {
                layer.loads += 1;
                layer.loaded = true;
            }
            if action == "unloaded" {
                layer.loaded = false;
            }
            if action == "computed" {
                layer.executions += 1;
            }
        }
        if action == "loaded" && !self.snapshot.loaded_components.contains(&component) {
            self.snapshot.loaded_components.push(component.clone());
        }
        if action == "unloaded" {
            self.snapshot.loaded_components.retain(|v| v != &component);
        }
        // Per-token progress stays in the snapshot. The short event log focuses
        // on load/compute/release and cannot grow with conversation length.
        if action != "restoring" && action != "retained" {
            self.sequence += 1;
            if self.snapshot.entries.len() == LOG_LIMIT {
                self.snapshot.entries.pop_front();
            }
            self.snapshot.entries.push_back(TraceEntry {
                sequence: self.sequence,
                elapsed_ms: self.elapsed(),
                action: action.into(),
                component,
                layer: index,
            });
        }
    }
    pub fn finish(&mut self, status: &str, message: Option<&str>) {
        self.snapshot.elapsed_ms = self.elapsed();
        self.started = None;
        self.snapshot.status = status.into();
        self.snapshot.message = message.map(|s| s.chars().take(512).collect());
        self.snapshot.phase = status.into();
        self.snapshot.current_layer = None;
        self.snapshot.component = None;
        self.snapshot.action = None;
        self.snapshot.current = None;
        self.snapshot.total = None;
        // Called only after generate() has returned and all RAII handles died.
        for layer in &mut self.snapshot.layers {
            layer.loaded = false;
            if layer.state != "waiting" {
                layer.state = "unloaded".into();
            }
        }
        self.snapshot.loaded_components.clear();
    }
    pub fn snapshot(&self) -> RunSnapshot {
        let mut value = self.snapshot.clone();
        value.elapsed_ms = self.elapsed();
        value
    }
}

pub fn proc_bytes(text: &str, key: &str) -> Option<u64> {
    let mut fields = text
        .lines()
        .find_map(|line| line.strip_prefix(key))?
        .split_whitespace();
    let value = fields.next()?.parse::<u64>().ok()?;
    if fields.next()? != "kB" {
        return None;
    }
    value.checked_mul(1024)
}
#[cfg(target_os = "android")]
pub fn memory_snapshot() -> Value {
    let process = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let system = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    json!({"processRssBytes":proc_bytes(&process,"VmRSS:"),
        "processPeakRssBytes":proc_bytes(&process,"VmHWM:"),
        "systemAvailableBytes":proc_bytes(&system,"MemAvailable:"),
        "systemTotalBytes":proc_bytes(&system,"MemTotal:")})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_exact_proc_fields_without_confusing_free_and_available() {
        let source = "MemFree: 5 kB\nMemAvailable: 1500 kB\nVmRSS: 900 kB\nVmHWM: 1200 kB\n";
        assert_eq!(proc_bytes(source, "MemAvailable:"), Some(1500 * 1024));
        assert_eq!(proc_bytes(source, "VmRSS:"), Some(900 * 1024));
        assert_eq!(proc_bytes(source, "MemTotal:"), None);
        assert_eq!(proc_bytes("VmRSS: 12 MB", "VmRSS:"), None);
        assert_eq!(proc_bytes("VmRSS: 18446744073709551615 kB", "VmRSS:"), None);
    }
    #[test]
    fn residency_tracks_reuse_release_and_new_request_independently() {
        let mut monitor = Monitor::default();
        monitor.begin("first");
        monitor.configure("Qwen", "compact", 24);
        for action in ["loading", "loaded", "computing", "computed", "unloaded"] {
            monitor
                .observe(&json!({"type":"trace","action":action,"component":"layer-00","layer":0}));
        }
        let first = monitor.snapshot();
        assert_eq!(first.layers[0].loads, 1);
        assert_eq!(first.layers[0].executions, 1);
        assert!(!first.layers[0].loaded);
        monitor
            .observe(&json!({"type":"trace","action":"loaded","component":"layer-01","layer":1}));
        assert_eq!(monitor.snapshot().loaded_components, vec!["layer-01"]);
        monitor.finish("cancelled", None);
        assert!(monitor.snapshot().loaded_components.is_empty());
        monitor
            .observe(&json!({"type":"trace","action":"loaded","component":"layer-02","layer":2}));
        assert!(!monitor.snapshot().layers[2].loaded);
        monitor.begin("second");
        assert!(monitor.snapshot().layers.is_empty());
        assert!(monitor.snapshot().entries.is_empty());
    }
    #[test]
    fn event_storage_is_bounded_and_does_not_capture_text() {
        let mut m = Monitor::default();
        m.begin("id");
        m.configure("model", "resident", 2);
        for _ in 0..1000 {
            m.observe(
                &json!({"type":"trace","action":"computed","component":"layer-00","layer":0}),
            );
        }
        m.observe(&json!({"type":"text","text":"private answer"}));
        let snapshot = m.snapshot();
        assert_eq!(snapshot.entries.len(), 64);
        assert_eq!(snapshot.layers[0].executions, 1000);
        assert!(
            !serde_json::to_string(&snapshot)
                .unwrap()
                .contains("private answer")
        );
    }
}
