use serde::{Deserialize, Serialize};
use std::process::Command;
use tauri::Manager;

#[derive(Debug, Serialize, Deserialize)]
struct SearchResult {
    file_name: String,
    page: i32,
    line_start: i32,
    line_end: i32,
    score: f64,
    text: String,
    source: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct AskResponse {
    answer: String,
    citations: Vec<Citation>,
    search_ms: f64,
    generation_ms: f64,
    confident: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct Citation {
    file_name: String,
    page: i32,
    line_start: i32,
    line_end: i32,
    file_path: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct IndexStats {
    documents: i32,
    chunks: i32,
    size_bytes: u64,
}

#[tauri::command]
fn search(query: String) -> Result<String, String> {
    let output = Command::new("python3")
        .args(["-m", "recall.cli", "search", &query, "--limit", "20"])
        .output()
        .map_err(|e| format!("Failed to run recall: {}", e))?;

    String::from_utf8(output.stdout).map_err(|e| format!("Invalid UTF-8: {}", e))
}

#[tauri::command]
fn ask(query: String) -> Result<String, String> {
    let output = Command::new("python3")
        .args(["-m", "recall.cli", "ask", &query])
        .output()
        .map_err(|e| format!("Failed to run recall: {}", e))?;

    String::from_utf8(output.stdout).map_err(|e| format!("Invalid UTF-8: {}", e))
}

#[tauri::command]
fn index_path(path: String) -> Result<String, String> {
    let output = Command::new("python3")
        .args(["-m", "recall.cli", "index", &path])
        .output()
        .map_err(|e| format!("Failed to run recall: {}", e))?;

    String::from_utf8(output.stdout).map_err(|e| format!("Invalid UTF-8: {}", e))
}

#[tauri::command]
fn get_stats() -> Result<String, String> {
    let output = Command::new("python3")
        .args(["-m", "recall.cli", "stats"])
        .output()
        .map_err(|e| format!("Failed to run recall: {}", e))?;

    String::from_utf8(output.stdout).map_err(|e| format!("Invalid UTF-8: {}", e))
}

#[tauri::command]
fn open_file(path: String, line: i32) -> Result<(), String> {
    // Open file in default editor at specified line
    #[cfg(target_os = "linux")]
    {
        Command::new("xdg-open")
            .arg(&path)
            .spawn()
            .map_err(|e| format!("Failed to open: {}", e))?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .args(["-a", "Visual Studio Code", &path])
            .spawn()
            .or_else(|_| Command::new("open").arg(&path).spawn())
            .map_err(|e| format!("Failed to open: {}", e))?;
    }
    #[cfg(target_os = "windows")]
    {
        Command::new("cmd")
            .args(["/c", "start", "", &path])
            .spawn()
            .map_err(|e| format!("Failed to open: {}", e))?;
    }
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .invoke_handler(tauri::generate_handler![
            search,
            ask,
            index_path,
            get_stats,
            open_file,
        ])
        .setup(|app| {
            #[cfg(debug_assertions)]
            {
                let window = app.get_webview_window("main").unwrap();
                window.open_devtools();
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Recall");
}
