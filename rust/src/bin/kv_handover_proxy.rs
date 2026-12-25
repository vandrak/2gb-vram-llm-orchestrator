use micro_vram_edge_node_rust::handover;
fn main() {
    if let Err(e) = handover::serve_from_args() {
        eprintln!("kv-handover-proxy: {e}");
        std::process::exit(2)
    }
}
