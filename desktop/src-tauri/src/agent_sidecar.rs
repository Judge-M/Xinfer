use serde::Serialize;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(target_os = "windows")]
#[link(name = "advapi32")]
extern "system" {
    fn SystemFunction036(random_buffer: *mut u8, random_buffer_length: u32) -> u8;
}

pub fn generate_session_token() -> String {
    let mut buf = [0u8; 32];
    #[cfg(target_os = "windows")]
    unsafe {
        let _ = SystemFunction036(buf.as_mut_ptr(), buf.len() as u32);
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(bytes) = std::fs::read("/dev/urandom") {
            for (dst, src) in buf.iter_mut().zip(bytes.iter()) {
                *dst = *src;
            }
        }
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn pick_free_loopback_port(preferred: u16) -> u16 {
    if let Ok(l) = TcpListener::bind(("127.0.0.1", preferred)) {
        return l.local_addr().map(|a| a.port()).unwrap_or(preferred);
    }
    TcpListener::bind(("127.0.0.1", 0))
        .ok()
        .and_then(|l| l.local_addr().ok().map(|a| a.port()))
        .unwrap_or(preferred)
}

pub struct AgentSidecarState {
    pub child: Mutex<Option<Child>>,
    pub port: u16,
    pub token: String,
    pub app_data_dir: PathBuf,
    pub tools_dir: Option<PathBuf>,
    pub swap_url: String,
    pub last_error: Mutex<Option<String>>,
}

#[derive(Serialize, Clone)]
pub struct AgentConnectionInfo {
    pub agent_url: String,
    pub agent_token: String,
    pub running: bool,
    pub python_path: Option<String>,
    pub tools_dir: Option<String>,
    pub error: Option<String>,
}

pub fn find_tools_root(swap_bin: Option<&PathBuf>, repo_root: Option<&PathBuf>) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(root) = repo_root {
        candidates.push(root.join("tools"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("tools"));
            candidates.push(exe_dir.join("..").join("tools"));
            candidates.push(exe_dir.join("..").join("..").join("tools"));
        }
    }
    if let Some(bin) = swap_bin {
        if let Some(p) = bin.parent() {
            candidates.push(p.join("tools"));
            candidates.push(p.join("..").join("tools"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("tools"));
        candidates.push(cwd.join("..").join("tools"));
    }

    for cand in candidates {
        if cand.join("xinfer_agent").join("server.py").exists() {
            return Some(cand.canonicalize().unwrap_or(cand));
        }
    }
    None
}

pub fn find_agent_python(app_data_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        app_data_dir.join("agent-venv").join("Scripts").join("python.exe"),
        app_data_dir.join("agent-venv").join("bin").join("python"),
        app_data_dir.join("venv").join("Scripts").join("python.exe"),
        app_data_dir.join("venv").join("bin").join("python"),
    ];
    for c in candidates {
        if c.exists() {
            return Some(c);
        }
    }
    None
}

fn check_python_has_agent_framework(py: &Path) -> bool {
    let mut cmd = Command::new(py);
    cmd.args(["-c", "import agent_framework, agent_framework.ag_ui, fastapi, mcp"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

pub fn spawn_agent_child(state: &AgentSidecarState) -> Result<(), String> {
    let mut guard = state.child.lock().map_err(|e| e.to_string())?;
    if let Some(ref mut ch) = *guard {
        if let Ok(None) = ch.try_wait() {
            return Ok(());
        }
    }
    *guard = None;

    let tools_dir = match state.tools_dir.as_ref() {
        Some(t) => t,
        None => {
            let msg = "tools/xinfer_agent/server.py not found alongside Xinfer Desktop.".to_string();
            if let Ok(mut err) = state.last_error.lock() {
                *err = Some(msg.clone());
            }
            return Err(msg);
        }
    };

    let py = match find_agent_python(&state.app_data_dir) {
        Some(p) if check_python_has_agent_framework(&p) => p,
        Some(_) => {
            let msg = "Python environment found, but agent-framework packages are not installed yet.".to_string();
            if let Ok(mut err) = state.last_error.lock() {
                *err = Some(msg.clone());
            }
            return Err(msg);
        }
        None => {
            let msg = "Agent Python runtime (%LOCALAPPDATA%\\Xinfer\\agent-venv) is not set up yet.".to_string();
            if let Ok(mut err) = state.last_error.lock() {
                *err = Some(msg.clone());
            }
            return Err(msg);
        }
    };

    let mut cmd = Command::new(&py);
    cmd.args([
        "-m",
        "xinfer_agent.server",
        "--host",
        "127.0.0.1",
        "--port",
        &state.port.to_string(),
        "--swap-url",
        &state.swap_url,
    ])
    .env("XINFER_AGENT_TOKEN", &state.token)
    .env("PYTHONPATH", tools_dir)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let child = cmd.spawn().map_err(|e| format!("Failed spawning xinfer_agent.server: {e}"))?;
    *guard = Some(child);
    if let Ok(mut err) = state.last_error.lock() {
        *err = None;
    }
    Ok(())
}

pub fn stop_agent_child(state: &AgentSidecarState) {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(mut ch) = guard.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}

pub fn build_connection_info(state: &AgentSidecarState) -> AgentConnectionInfo {
    let running = state
        .child
        .lock()
        .ok()
        .and_then(|mut g| g.as_mut().and_then(|c| c.try_wait().ok().map(|w| w.is_none())))
        .unwrap_or(false);
    let err = state.last_error.lock().ok().and_then(|g| g.clone());
    AgentConnectionInfo {
        agent_url: format!("http://127.0.0.1:{}", state.port),
        agent_token: state.token.clone(),
        running,
        python_path: find_agent_python(&state.app_data_dir).map(|p| p.to_string_lossy().to_string()),
        tools_dir: state.tools_dir.as_ref().map(|p| p.to_string_lossy().to_string()),
        error: err,
    }
}

#[tauri::command]
pub fn get_agent_info(state: tauri::State<AgentSidecarState>) -> AgentConnectionInfo {
    build_connection_info(&state)
}

#[tauri::command]
pub fn restart_agent_server(state: tauri::State<AgentSidecarState>) -> Result<AgentConnectionInfo, String> {
    stop_agent_child(&state);
    spawn_agent_child(&state)?;
    Ok(build_connection_info(&state))
}

#[tauri::command]
pub async fn setup_agent_env(state: tauri::State<'_, AgentSidecarState>) -> Result<AgentConnectionInfo, String> {
    let tools_dir = state
        .tools_dir
        .clone()
        .ok_or_else(|| "tools/xinfer_agent not found.".to_string())?;
    let reqs = tools_dir.join("xinfer_agent").join("requirements.txt");
    if !reqs.exists() {
        return Err(format!("requirements.txt not found at {}", reqs.display()));
    }
    let app_data = state.app_data_dir.clone();
    let target_venv = app_data.join("agent-venv");

    // Pick base Python (prefer Xinfer venv or system python)
    let base_py = [
        app_data.join("venv").join("Scripts").join("python.exe"),
        PathBuf::from("python"),
    ]
    .into_iter()
    .find(|p| p.exists() || p == Path::new("python"))
    .ok_or_else(|| "Python 3.11+ was not found on this machine.".to_string())?;

    let status_res = tauri::async_runtime::spawn_blocking(move || -> Result<(), String> {
        if !target_venv.join("Scripts").join("python.exe").exists() {
            let mut c = Command::new(&base_py);
            c.args(["-m", "venv", &target_venv.to_string_lossy()]);
            #[cfg(target_os = "windows")]
            c.creation_flags(CREATE_NO_WINDOW);
            let st = c.status().map_err(|e| format!("venv creation failed: {e}"))?;
            if !st.success() {
                return Err("Failed creating %LOCALAPPDATA%\\Xinfer\\agent-venv".to_string());
            }
        }
        let venv_py = target_venv.join("Scripts").join("python.exe");
        let mut pip = Command::new(&venv_py);
        pip.args(["-m", "pip", "install", "-r", &reqs.to_string_lossy()]);
        #[cfg(target_os = "windows")]
        pip.creation_flags(CREATE_NO_WINDOW);
        let st2 = pip.status().map_err(|e| format!("pip install failed: {e}"))?;
        if !st2.success() {
            return Err("pip install -r requirements.txt failed".to_string());
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?;

    status_res?;
    stop_agent_child(&state);
    spawn_agent_child(&state)?;
    Ok(build_connection_info(&state))
}

#[tauri::command]
pub async fn pick_folder(initial_dir: Option<String>, title: Option<String>) -> Result<Option<String>, String> {
    #[cfg(target_os = "windows")]
    {
        tauri::async_runtime::spawn_blocking(move || -> Result<Option<String>, String> {
            let safe_title = title
                .unwrap_or_else(|| "Select Folder".to_string())
                .replace('\'', "''");
            let init = initial_dir.unwrap_or_default().replace('\'', "''");
            let script = format!(
                "Add-Type -AssemblyName System.Windows.Forms; \
                 $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
                 $d.Description = '{safe_title}'; \
                 $d.UseDescriptionForTitle = $true; \
                 if ('{init}' -and (Test-Path '{init}')) {{ $d.SelectedPath = '{init}' }}; \
                 if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.SelectedPath }}"
            );
            let out = Command::new("powershell")
                .args(["-NoProfile", "-STA", "-Command", &script])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                .map_err(|e| format!("Folder dialog failed: {e}"))?;
            let selected = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if selected.is_empty() {
                Ok(None)
            } else {
                Ok(Some(selected))
            }
        })
        .await
        .map_err(|e| e.to_string())?
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (initial_dir, title);
        Ok(None)
    }
}
