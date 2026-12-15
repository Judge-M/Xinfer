mod agent_sidecar;

use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use tauri::{Emitter, Manager, RunEvent};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

const SWAP_PORT: u16 = 8080;

struct SwapState {
    child: Mutex<Option<Child>>,
    config_path: PathBuf,
    models_dir: PathBuf,
    wcache_dir: PathBuf,
    disk_kv_dir: PathBuf,
    swap_bin: Option<PathBuf>,
    repo_root: Option<PathBuf>,
}

#[derive(Serialize)]
struct DefaultPaths {
    app_version: String,
    swap_url: String,
    config_path: String,
    models_dir: String,
    wcache_dir: String,
    disk_kv_dir: String,
    swap_binary_found: bool,
}

#[derive(Clone, Serialize)]
struct UpdateProgressPayload {
    phase: String,
    message: String,
}

fn find_swap_binary() -> (Option<PathBuf>, Option<PathBuf>) {
    let exe_name = if cfg!(windows) {
        "xinfer-swap.exe"
    } else {
        "xinfer-swap"
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let direct = dir.join(exe_name);
            if direct.is_file() {
                return (Some(direct), dir.parent().map(Path::to_path_buf));
            }
            let sub_bin = dir.join("bin").join(exe_name);
            if sub_bin.is_file() {
                return (Some(sub_bin), Some(dir.to_path_buf()));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for base in [cwd.as_path(), cwd.parent().unwrap_or(cwd.as_path())] {
            let dev = base
                .join("build")
                .join("rtx5080-win-dev")
                .join("bin")
                .join(exe_name);
            if dev.is_file() {
                return (Some(dev), Some(base.to_path_buf()));
            }
            let rel = base
                .join("build")
                .join("rtx5080-win-release")
                .join("bin")
                .join(exe_name);
            if rel.is_file() {
                return (Some(rel), Some(base.to_path_buf()));
            }
        }
    }
    (None, None)
}

fn app_data_root() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("Xinfer");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".xinfer");
    }
    PathBuf::from(".xinfer")
}

fn ensure_initial_config(
    config_path: &Path,
    models_dir: &Path,
    wcache_dir: &Path,
    disk_kv_dir: &Path,
    repo_root: &Option<PathBuf>,
) {
    let _ = std::fs::create_dir_all(models_dir);
    let _ = std::fs::create_dir_all(wcache_dir);
    let _ = std::fs::create_dir_all(disk_kv_dir);
    if config_path.exists() {
        return;
    }
    if let Some(parent) = config_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let initial = serde_json::json!({
        "host": "127.0.0.1",
        "port": SWAP_PORT,
        "models_dir": models_dir.to_string_lossy(),
        "wcache_dir": wcache_dir.to_string_lossy(),
        "disk_kv_dir": disk_kv_dir.to_string_lossy(),
        "repo_root": repo_root.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
        "ttl_seconds": 900,
        "health_timeout_seconds": 240,
        "models": []
    });
    if let Ok(text) = serde_json::to_string_pretty(&initial) {
        let _ = std::fs::write(config_path, text);
    }
}

fn spawn_swap_child(state: &SwapState) {
    let mut guard = state.child.lock().unwrap();
    if let Some(ref mut existing) = *guard {
        if let Ok(None) = existing.try_wait() {
            return;
        }
    }
    let Some(ref bin) = state.swap_bin else {
        return;
    };
    let mut cmd = Command::new(bin);
    cmd.arg("--config")
        .arg(&state.config_path)
        .arg("--port")
        .arg(SWAP_PORT.to_string())
        .arg("--models-dir")
        .arg(&state.models_dir);
    if let Some(ref root) = state.repo_root {
        cmd.arg("--repo-root").arg(root);
    }
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    if let Ok(child) = cmd.spawn() {
        *guard = Some(child);
    }
}

fn stop_swap_child(state: &SwapState) {
    let mut guard = state.child.lock().unwrap();
    if let Some(mut child) = guard.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[tauri::command]
fn get_default_paths(state: tauri::State<'_, SwapState>) -> DefaultPaths {
    DefaultPaths {
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        swap_url: format!("http://127.0.0.1:{SWAP_PORT}"),
        config_path: state.config_path.to_string_lossy().to_string(),
        models_dir: state.models_dir.to_string_lossy().to_string(),
        wcache_dir: state.wcache_dir.to_string_lossy().to_string(),
        disk_kv_dir: state.disk_kv_dir.to_string_lossy().to_string(),
        swap_binary_found: state.swap_bin.is_some(),
    }
}

#[tauri::command]
fn restart_swap_server(state: tauri::State<'_, SwapState>) -> bool {
    stop_swap_child(&state);
    spawn_swap_child(&state);
    state.swap_bin.is_some()
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    if !url.starts_with("https://github.com/Judge-M/Xinfer") {
        return Err("unsupported external URL".to_string());
    }
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        Command::new("cmd")
            .args(["/C", "start", "", &url])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("failed to open URL: {e}"))?;
        return Ok(());
    }
    #[cfg(not(windows))]
    {
        Command::new("xdg-open")
            .arg(&url)
            .spawn()
            .map_err(|e| format!("failed to open URL: {e}"))?;
        Ok(())
    }
}

#[tauri::command]
fn install_release_update(
    app_handle: tauri::AppHandle,
    download_url: String,
    asset_name: String,
) -> Result<(), String> {
    let trusted = download_url.starts_with("https://github.com/Judge-M/Xinfer/releases/download/")
        || download_url.starts_with("https://objects.githubusercontent.com/");
    if !trusted {
        return Err("untrusted update download URL".to_string());
    }
    if asset_name.is_empty()
        || !asset_name.ends_with(".exe")
        || asset_name.contains(['/', '\\', ':'])
        || asset_name.contains("..")
    {
        return Err("invalid Windows setup installer filename".to_string());
    }

    let updates_dir = app_data_root().join("updates");
    std::fs::create_dir_all(&updates_dir)
        .map_err(|e| format!("cannot create updates dir: {e}"))?;
    let dest_path = updates_dir.join(&asset_name);

    std::thread::spawn(move || {
        let emit_status = |phase: &str, msg: &str| {
            let _ = app_handle.emit(
                "update-status",
                UpdateProgressPayload {
                    phase: phase.to_string(),
                    message: msg.to_string(),
                },
            );
        };

        emit_status("downloading", &format!("Downloading {asset_name}..."));

        let mut curl_cmd = Command::new("curl.exe");
        curl_cmd.args([
            "-fL",
            "--retry",
            "3",
            "--connect-timeout",
            "15",
            "-o",
            &dest_path.to_string_lossy(),
            &download_url,
        ]);
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            curl_cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let dl_ok = match curl_cmd.status() {
            Ok(st) if st.success() => std::fs::metadata(&dest_path)
                .map(|m| m.len() >= 1_048_576)
                .unwrap_or(false),
            _ => false,
        };
        if !dl_ok {
            let _ = std::fs::remove_file(&dest_path);
            emit_status("error", "Failed to download installer from GitHub Releases.");
            return;
        }

        emit_status("installing", "Stopping xinfer-swap and launching installer...");
        let state = app_handle.state::<SwapState>();
        stop_swap_child(&state);

        let mut inst_cmd = Command::new(&dest_path);
        inst_cmd.args(["/SILENT", "/CLOSEAPPLICATIONS", "/NORESTART"]);
        match inst_cmd.spawn() {
            Ok(_) => {
                app_handle.exit(0);
            }
            Err(err) => {
                spawn_swap_child(&state);
                emit_status("error", &format!("Failed to start installer: {err}"));
            }
        }
    });

    Ok(())
}

pub fn run() {
    let root = app_data_root();
    let config_path = root.join("xinfer-models.json");
    let models_dir = root.join("models");
    let wcache_dir = root.join("wcache");
    let disk_kv_dir = root.join("disk-kv");
    let (swap_bin, repo_root) = find_swap_binary();

    ensure_initial_config(&config_path, &models_dir, &wcache_dir, &disk_kv_dir, &repo_root);

    let agent_tools_dir = agent_sidecar::find_tools_root(swap_bin.as_ref(), repo_root.as_ref());
    let agent_port = agent_sidecar::pick_free_loopback_port(8090);
    let agent_state = agent_sidecar::AgentSidecarState {
        child: Mutex::new(None),
        port: agent_port,
        token: agent_sidecar::generate_session_token(),
        app_data_dir: root.clone(),
        tools_dir: agent_tools_dir,
        swap_url: format!("http://127.0.0.1:{SWAP_PORT}"),
        last_error: Mutex::new(None),
    };
    let _ = agent_sidecar::spawn_agent_child(&agent_state);

    let swap_state = SwapState {
        child: Mutex::new(None),
        config_path,
        models_dir,
        wcache_dir,
        disk_kv_dir,
        swap_bin,
        repo_root,
    };
    spawn_swap_child(&swap_state);

    let app = tauri::Builder::default()
        .manage(swap_state)
        .manage(agent_state)
        .invoke_handler(tauri::generate_handler![
            get_default_paths,
            restart_swap_server,
            open_external_url,
            install_release_update,
            agent_sidecar::get_agent_info,
            agent_sidecar::restart_agent_server,
            agent_sidecar::setup_agent_env,
            agent_sidecar::pick_folder
        ])
        .build(tauri::generate_context!())
        .expect("failed to build Xinfer desktop runtime");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            let state = app_handle.state::<SwapState>();
            stop_swap_child(&state);
            let astate = app_handle.state::<agent_sidecar::AgentSidecarState>();
            agent_sidecar::stop_agent_child(&astate);
        }
    });
}
