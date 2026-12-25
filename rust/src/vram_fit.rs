use crate::gguf::{Gguf, Value};
const MIB: u64 = 1024 * 1024;
#[derive(Debug, Clone)]
pub struct Plan {
    pub model: String,
    pub quantization: String,
    pub layers: u64,
    pub embedding: u64,
    pub ffn: u64,
    pub kv_heads: u64,
    pub ctx: u64,
    pub ctk: String,
    pub ctv: String,
    pub ngl: u64,
    pub backend: String,
    pub vram_mib: u64,
    pub estimated_weight_bytes: u64,
    pub estimated_fixed_weight_bytes: u64,
    pub estimated_layer_bytes: Vec<u64>,
    pub estimated_kv_bytes: u64,
    pub reserve_bytes: u64,
}
fn get(g: &Gguf, k: &str) -> Option<u64> {
    g.metadata
        .iter()
        .find(|x| x.0 == k)
        .and_then(|x| match x.1 {
            Value::U64(v) => Some(v),
            _ => None,
        })
}
fn get_array<'a>(g: &'a Gguf, k: &str) -> Option<&'a [u64]> {
    g.metadata
        .iter()
        .find(|x| x.0 == k)
        .and_then(|x| match &x.1 {
            Value::U64Array(v) => Some(v.as_slice()),
            _ => None,
        })
}
fn gets<'a>(g: &'a Gguf, k: &str) -> Option<&'a str> {
    g.metadata
        .iter()
        .find(|x| x.0 == k)
        .and_then(|x| match &x.1 {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        })
}
fn qname(id: u32) -> String {
    let s = match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "IQ1_M",
        25 => "BF16",
        26 => "Q4_0_4_4",
        27 => "Q4_0_4_8",
        28 => "TQ1_0",
        29 => "TQ2_0",
        _ => return format!("GGML_TYPE_{id}"),
    };
    s.into()
}
fn quant_bytes(t: &str) -> Option<f64> {
    match t {
        "f16" | "bf16" => Some(2.),
        "q8_0" => Some(1.0625),
        "q4_0" => Some(0.5625),
        _ => None,
    }
}
pub fn solve(
    g: &Gguf,
    vram_mib: u64,
    ctx: u64,
    ctk: &str,
    ctv: &str,
    backend: &str,
) -> Result<Plan, String> {
    let arch = gets(g, "general.architecture").unwrap_or("llama");
    let key = |name: &str| format!("{arch}.{name}");
    let layers = get(g, &key("block_count")).unwrap_or(0);
    let emb = get(g, &key("embedding_length")).unwrap_or(0);
    let ffn = get(g, &key("feed_forward_length")).unwrap_or(0);
    if layers < 1 || emb < 1 {
        return Err("missing layer or embedding metadata".into());
    }
    let head_count = get(g, &key("attention.head_count"));
    let kv_array = get_array(g, &key("attention.head_count_kv")).filter(|a| !a.is_empty());
    let kv_scalar = get(g, &key("attention.head_count_kv"))
        .or(head_count)
        .unwrap_or(1);
    let kvh = match kv_array {
        Some(arr) => arr.iter().copied().max().unwrap_or(kv_scalar),
        None => kv_scalar,
    };
    let kh = get(g, &key("attention.key_length")).unwrap_or(emb / head_count.unwrap_or(kvh).max(1));
    let vh = get(g, &key("attention.value_length")).unwrap_or(kh);
    let kv_lora_rank = get(g, &key("attention.kv_lora_rank")).filter(|&v| v > 0);
    let qk_rope_head_dim = get(g, &key("attention.qk_rope_head_dim")).unwrap_or(0);
    let sliding = get(g, &key("attention.sliding_window")).filter(|&v| v > 0);
    let kb = quant_bytes(ctk).ok_or("ctk/ctv must be f16, bf16, q8_0, or q4_0")?;
    let vb = quant_bytes(ctv).ok_or("ctk/ctv must be f16, bf16, q8_0, or q4_0")?;
    let mut hist = std::collections::BTreeMap::<u32, u64>::new();
    let mut layer_bytes = vec![0u64; layers as usize];
    let mut total = 0u64;
    for t in &g.tensors {
        let b = t.bytes();
        total = total.saturating_add(b);
        *hist.entry(t.type_id).or_default() += b;
        if let Some(i) = t
            .name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok())
        {
            if i < layer_bytes.len() {
                layer_bytes[i] = layer_bytes[i].saturating_add(b)
            }
        }
    }
    let qid = hist
        .iter()
        .max_by_key(|(_, n)| *n)
        .map(|(id, _)| *id)
        .unwrap_or(get(g, "general.file_type").unwrap_or(0) as u32);
    let fixed = total.saturating_sub(layer_bytes.iter().sum::<u64>());
    let kvpt = match (kv_lora_rank, kv_array) {
        (Some(rank), _) => layers as f64 * rank.saturating_add(qk_rope_head_dim) as f64 * kb,
        (None, Some(arr)) => {
            let total_heads: u64 = (0..layers as usize)
                .map(|i| arr.get(i).copied().unwrap_or(*arr.last().unwrap()))
                .fold(0u64, |a, b| a.saturating_add(b));
            total_heads as f64 * (kh as f64 * kb + vh as f64 * vb)
        }
        (None, None) => layers as f64 * kvh as f64 * (kh as f64 * kb + vh as f64 * vb),
    };
    let kv_tokens = |t: u64| sliding.map_or(t, |sw| t.min(sw));
    let chosen = match backend {
        "auto" | "cuda" => "CUDA0",
        "vulkan" => "Vulkan0",
        _ => return Err("backend must be auto, cuda, or vulkan".into()),
    };
    let reserve = if chosen == "CUDA0" {
        256 * MIB
    } else {
        384 * MIB
    };
    let budget = (vram_mib.saturating_mul(MIB))
        .saturating_sub(reserve)
        .saturating_sub((kv_tokens(ctx) as f64 * kvpt) as u64)
        .saturating_sub(fixed);
    let mut selected = 0u64;
    let mut used = 0u64;
    for size in layer_bytes.iter().rev() {
        if used.saturating_add(*size) > budget {
            break;
        }
        used += size;
        selected += 1
    }
    let mut fit = ctx;
    if selected == 0 {
        let capacity = (((vram_mib.saturating_mul(MIB).saturating_sub(reserve)) as f64)
            / kvpt.max(1.))
        .floor() as u64;
        let ceiling = match sliding {
            Some(sw) if capacity >= sw => ctx,
            _ => 128.max(capacity),
        };
        fit = ceiling;
    }
    let fit = ctx.min(fit);
    Ok(Plan {
        model: gets(g, "general.name").unwrap_or("model").into(),
        quantization: qname(qid),
        layers,
        embedding: emb,
        ffn,
        kv_heads: kvh,
        ctx: fit,
        ctk: ctk.into(),
        ctv: ctv.into(),
        ngl: selected,
        backend: chosen.into(),
        vram_mib,
        estimated_weight_bytes: total,
        estimated_fixed_weight_bytes: fixed,
        estimated_layer_bytes: layer_bytes,
        estimated_kv_bytes: (kv_tokens(fit) as f64 * kvpt) as u64,
        reserve_bytes: reserve,
    })
}
impl Plan {
    pub fn args(&self) -> Vec<String> {
        vec![
            "-ngl".into(),
            self.ngl.to_string(),
            "-c".into(),
            self.ctx.to_string(),
            "-ctk".into(),
            self.ctk.clone(),
            "-ctv".into(),
            self.ctv.clone(),
            "--device".into(),
            self.backend.clone(),
        ]
    }
    pub fn json(&self) -> String {
        format!("{{\n  \"model\": {},\n  \"quantization\": {},\n  \"layers\": {},\n  \"embedding\": {},\n  \"ffn\": {},\n  \"kv_heads\": {},\n  \"ctx\": {},\n  \"ctk\": {},\n  \"ctv\": {},\n  \"ngl\": {},\n  \"backend\": {},\n  \"vram_mib\": {},\n  \"estimated_weight_bytes\": {},\n  \"estimated_fixed_weight_bytes\": {},\n  \"estimated_layer_bytes\": {:?},\n  \"estimated_kv_bytes\": {},\n  \"reserve_bytes\": {},\n  \"parameters\": {:?}\n}}",esc(&self.model),esc(&self.quantization),self.layers,self.embedding,self.ffn,self.kv_heads,self.ctx,esc(&self.ctk),esc(&self.ctv),self.ngl,esc(&self.backend),self.vram_mib,self.estimated_weight_bytes,self.estimated_fixed_weight_bytes,self.estimated_layer_bytes,self.estimated_kv_bytes,self.reserve_bytes,self.args())
    }
    pub fn yaml(&self) -> String {
        format!("model: {}\nquantization: {}\nlayers: {}\nembedding: {}\nffn: {}\nkv_heads: {}\nctx: {}\nctk: {}\nctv: {}\nngl: {}\nbackend: {}\nvram_mib: {}\nestimated_weight_bytes: {}\nestimated_fixed_weight_bytes: {}\nestimated_layer_bytes: {:?}\nestimated_kv_bytes: {}\nreserve_bytes: {}\nparameters: {:?}",self.model,self.quantization,self.layers,self.embedding,self.ffn,self.kv_heads,self.ctx,self.ctk,self.ctv,self.ngl,self.backend,self.vram_mib,self.estimated_weight_bytes,self.estimated_fixed_weight_bytes,self.estimated_layer_bytes,self.estimated_kv_bytes,self.reserve_bytes,self.args())
    }
}
fn esc(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c <= '\u{1f}' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{read, synthetic_header};
    use std::io::Cursor;
    #[test]
    fn five_profiles_and_partial_offload() {
        let profiles = [
            ("MiniCPM5-2B-Q4_K_M", 24, 2304, 6144, 12, 32000, 2),
            ("Qwen3.5-4B-UD-IQ3_XXS", 32, 2560, 6912, 8, 151936, 18),
            ("SmolVLM2-256M", 12, 768, 2048, 12, 32000, 2),
            ("Moon-Beam-IQ1_M", 24, 2048, 5632, 8, 32000, 2),
            ("Bonsai-Q2_0", 28, 2048, 5632, 8, 32000, 2),
        ];
        for (n, l, e, f, k, v, q) in profiles {
            let g = read(Cursor::new(synthetic_header(l, e, f, k, v, q, n))).unwrap();
            let ctx = if n.starts_with("Qwen") { 7680 } else { 4096 };
            let p = solve(&g, 1920, ctx, "q8_0", "q4_0", "auto").unwrap();
            assert_eq!(p.model, n);
            assert_eq!(p.layers, l as u64);
            assert!(p.ngl > 0 && p.ngl <= l as u64);
            assert_eq!(p.backend, "CUDA0");
            if n.starts_with("Qwen") {
                assert_eq!(p.ngl, 18)
            }
            assert_eq!(p.ctv, "q4_0");
        }
    }
    #[test]
    fn backend_validation_and_q4_is_opt_in() {
        let g = read(Cursor::new(synthetic_header(
            4, 512, 1024, 4, 128, 2, "tiny",
        )))
        .unwrap();
        assert_eq!(
            solve(&g, 1920, 4096, "q8_0", "q8_0", "vulkan")
                .unwrap()
                .backend,
            "Vulkan0"
        );
        assert_eq!(
            solve(&g, 1920, 4096, "q8_0", "q4_0", "auto").unwrap().ctv,
            "q4_0"
        );
        assert!(solve(&g, 1920, 4096, "bad", "q8_0", "auto").is_err());
        assert!(solve(&g, 1920, 4096, "q8_0", "q8_0", "bad").is_err());
    }
    fn fixture(meta: &[(&str, Value)]) -> Gguf {
        Gguf {
            version: 3,
            metadata: meta
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.clone()))
                .collect(),
            tensors: vec![],
        }
    }
    fn n(v: u64) -> Value {
        Value::U64(v)
    }
    #[test]
    fn non_llama_architecture_keys_are_resolved() {
        let g = fixture(&[
            ("general.architecture", Value::String("qwen2".into())),
            ("general.name", Value::String("qwen2-test".into())),
            ("qwen2.block_count", n(4)),
            ("qwen2.embedding_length", n(512)),
            ("qwen2.feed_forward_length", n(1024)),
            ("qwen2.attention.head_count", n(8)),
            ("qwen2.attention.head_count_kv", n(2)),
            ("qwen2.attention.key_length", n(64)),
            ("qwen2.attention.value_length", n(64)),
        ]);
        let p = solve(&g, 1920, 4096, "q8_0", "q8_0", "auto").unwrap();
        assert_eq!(p.layers, 4);
        assert_eq!(p.ffn, 1024);
        assert_eq!(p.kv_heads, 2);
        assert_eq!(p.estimated_kv_bytes, 4096 * 4 * 2 * 136);
    }
    #[test]
    fn per_layer_head_count_kv_array_is_summed() {
        let g = fixture(&[
            ("general.architecture", Value::String("qwen2".into())),
            ("qwen2.block_count", n(4)),
            ("qwen2.embedding_length", n(512)),
            ("qwen2.attention.head_count", n(8)),
            (
                "qwen2.attention.head_count_kv",
                Value::U64Array(vec![4, 2, 2, 1]),
            ),
            ("qwen2.attention.key_length", n(64)),
            ("qwen2.attention.value_length", n(64)),
        ]);
        let p = solve(&g, 1920, 4096, "q8_0", "q8_0", "auto").unwrap();
        assert_eq!(p.kv_heads, 4);
        assert_eq!(p.estimated_kv_bytes, 4096 * 9 * 136);
    }
    #[test]
    fn sliding_window_caps_kv_tokens() {
        let g = fixture(&[
            ("general.architecture", Value::String("gemma2".into())),
            ("gemma2.block_count", n(4)),
            ("gemma2.embedding_length", n(512)),
            ("gemma2.feed_forward_length", n(2048)),
            ("gemma2.attention.head_count", n(8)),
            ("gemma2.attention.head_count_kv", n(4)),
            ("gemma2.attention.key_length", n(64)),
            ("gemma2.attention.value_length", n(64)),
            ("gemma2.attention.sliding_window", n(512)),
        ]);
        let p = solve(&g, 1920, 4096, "q8_0", "q8_0", "auto").unwrap();
        assert_eq!(p.ctx, 4096);
        assert_eq!(p.estimated_kv_bytes, 512 * 4 * 4 * 136);
        let p = solve(&g, 1920, 256, "q8_0", "q8_0", "auto").unwrap();
        assert_eq!(p.estimated_kv_bytes, 256 * 4 * 4 * 136);
    }
    #[test]
    fn mla_uses_lora_rank_and_rope_dim() {
        let g = fixture(&[
            ("general.architecture", Value::String("deepseek2".into())),
            ("deepseek2.block_count", n(4)),
            ("deepseek2.embedding_length", n(512)),
            ("deepseek2.feed_forward_length", n(1024)),
            ("deepseek2.attention.head_count", n(8)),
            ("deepseek2.attention.head_count_kv", n(8)),
            ("deepseek2.attention.key_length", n(128)),
            ("deepseek2.attention.value_length", n(128)),
            ("deepseek2.attention.kv_lora_rank", n(512)),
            ("deepseek2.attention.qk_rope_head_dim", n(64)),
        ]);
        let p = solve(&g, 1920, 4096, "q8_0", "q8_0", "auto").unwrap();
        assert_eq!(p.layers, 4);
        assert_eq!(p.ffn, 1024);
        assert_eq!(p.estimated_kv_bytes, 4096 * 4 * 576 * 17 / 16);
    }
    #[test]
    fn iq4_nl_quantization_name_has_no_leading_space() {
        assert_eq!(qname(20), "IQ4_NL");
        let g = fixture(&[
            ("general.file_type", n(20)),
            ("llama.block_count", n(2)),
            ("llama.embedding_length", n(256)),
            ("llama.attention.head_count", n(4)),
            ("llama.attention.head_count_kv", n(2)),
            ("llama.attention.key_length", n(64)),
            ("llama.attention.value_length", n(64)),
        ]);
        let p = solve(&g, 1920, 4096, "q8_0", "q8_0", "auto").unwrap();
        assert_eq!(p.quantization, "IQ4_NL");
    }
    #[test]
    fn requires_layer_and_embedding() {
        let g = Gguf {
            version: 3,
            metadata: vec![],
            tensors: vec![],
        };
        assert!(solve(&g, 1920, 4096, "q8_0", "q8_0", "auto").is_err());
    }
}
