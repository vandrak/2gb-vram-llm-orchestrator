use micro_vram_edge_node_rust::gguf::synthetic_header;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn fixture_path() -> PathBuf {
    std::env::temp_dir().join(format!(
        "vram-fit-cli-{}-{}.gguf",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

#[test]
fn cli_defaults_to_q8_and_warns_for_explicit_q4() {
    let path = fixture_path();
    fs::write(&path, synthetic_header(4, 512, 1024, 4, 128, 2, "cli-test")).unwrap();
    let default = Command::new(env!("CARGO_BIN_EXE_vram-fit"))
        .arg(&path)
        .output()
        .unwrap();
    assert!(default.status.success());
    let json: String = String::from_utf8(default.stdout).unwrap();
    assert!(json.contains("\"ctk\": \"q8_0\""));
    assert!(json.contains("\"ctv\": \"q8_0\""));
    assert!(default.stderr.is_empty());

    let q4 = Command::new(env!("CARGO_BIN_EXE_vram-fit"))
        .arg(&path)
        .args(["--ctv", "q4_0"])
        .output()
        .unwrap();
    assert!(q4.status.success());
    assert!(String::from_utf8_lossy(&q4.stdout).contains("\"ctv\": \"q4_0\""));
    assert!(String::from_utf8_lossy(&q4.stderr).contains("repeat-loop risk"));
    fs::remove_file(path).unwrap();
}

#[test]
fn cli_rejects_malformed_gguf() {
    let path = fixture_path();
    fs::write(&path, b"bad GGUF").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_vram-fit"))
        .arg(&path)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("not a GGUF file"));
    fs::remove_file(path).unwrap();
}
