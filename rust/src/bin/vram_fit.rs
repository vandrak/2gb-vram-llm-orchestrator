use micro_vram_edge_node_rust::{gguf, vram_fit};
use std::{env, process};
fn main() {
    if let Err(e) = run() {
        eprintln!("vram-fit: {e}");
        process::exit(2)
    }
}
fn run() -> Result<(), String> {
    let mut a = env::args().skip(1);
    let model=a.next().ok_or("usage: vram-fit MODEL [--vram-mib N] [--ctx N] [--ctk TYPE] [--ctv TYPE] [--backend auto|cuda|vulkan] [--format json|yaml|args]")?;
    let (mut vram, mut ctx, mut ctk, mut ctv, mut backend, mut format) = (
        1920,
        4096,
        "q8_0".to_string(),
        "q8_0".to_string(),
        "auto".to_string(),
        "json".to_string(),
    );
    while let Some(k) = a.next() {
        let v = a.next().ok_or_else(|| format!("missing value for {k}"))?;
        match k.as_str() {
            "--vram-mib" => vram = v.parse().map_err(|_| "invalid vram-mib")?,
            "--ctx" => ctx = v.parse().map_err(|_| "invalid ctx")?,
            "--ctk" => ctk = v,
            "--ctv" => ctv = v,
            "--backend" => backend = v,
            "--format" => format = v,
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if ctv == "q4_0" {
        eprintln!("warning: ctv=q4_0 is explicitly selected; Vulkan KV repeat-loop risk observed, prefer q8_0")
    }
    let g = gguf::read_path(std::path::Path::new(&model)).map_err(|e| e.to_string())?;
    let p = vram_fit::solve(&g, vram, ctx, &ctk, &ctv, &backend)?;
    match format.as_str() {
        "json" => println!("{}", p.json()),
        "yaml" => println!("{}", p.yaml()),
        "args" => println!("{}", p.args().join(" ")),
        _ => return Err("format must be json, yaml, or args".into()),
    }
    Ok(())
}
