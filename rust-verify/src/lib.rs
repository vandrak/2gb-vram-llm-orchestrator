#[cfg(test)]
#[derive(Clone, Copy)]
struct Block {
    d: f32,
    qs: [u8; 16],
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e = 113u32;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

fn load_byte(words: &[u32], byte_offset: usize) -> u8 {
    let word = words[byte_offset >> 2];
    ((word >> ((byte_offset & 3) * 8)) & 0xff) as u8
}

fn load_scale(words: &[u32], byte_offset: usize) -> f32 {
    let word = words[byte_offset >> 2];
    let shift = (byte_offset & 2) * 8;
    f16_to_f32(((word >> shift) & 0xffff) as u16)
}

// Tests use exactly representable binary16 scales (binary fractions).
#[cfg(test)]
fn encode_scale(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = ((bits >> 13) & 0x03ff) as u16;
    sign | ((exp as u16) << 10) | frac
}

pub fn matvec_u32(words: &[u32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(cols % 32, 0);
    assert_eq!(x.len(), cols);
    let blocks_per_row = cols / 32;
    let mut out = vec![0.0; rows];
    for row in 0..rows {
        let mut sum = 0.0f32;
        for col in 0..cols {
            let block = col / 32;
            let within = col % 32;
            let base = (row * blocks_per_row + block) * 18;
            let d = load_scale(words, base);
            let packed = load_byte(words, base + 2 + (within & 15));
            let q = if within < 16 { packed & 15 } else { packed >> 4 };
            sum += (q as f32 - 8.0) * d * x[col];
        }
        out[row] = sum;
    }
    out
}

#[cfg(test)]
fn reference(blocks: &[Block], x: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows).map(|row| {
        let mut sum = 0.0f64;
        for col in 0..cols {
            let block = blocks[row * (cols / 32) + col / 32];
            let within = col % 32;
            let packed = block.qs[within & 15];
            let q = if within < 16 { packed & 15 } else { packed >> 4 };
            sum += ((q as f64 - 8.0) * block.d as f64) * x[col] as f64;
        }
        sum
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn signed(&mut self) -> f32 { (self.next() as i32 as f32) / i32::MAX as f32 }
    }

    fn blocks(rng: &mut Rng, n: usize) -> Vec<Block> {
        (0..n).map(|_| {
            let mut qs = [0u8; 16];
            for q in &mut qs { *q = (rng.next() & 0xff) as u8; }
            let scale = (rng.next() % 15 + 1) as f32 / 16.0;
            Block { d: scale, qs }
        }).collect()
    }

    #[test]
    fn fixed_seed_1000_vectors_relative_l2_and_no_oob() {
        let mut rng = Rng(0x4d59_5df4_d0f3_3173);
        let mut err2 = 0.0f64;
        let mut ref2 = 0.0f64;
        let mut reads = 0usize;
        let mut oob = 0usize;
        for case in 0..1000 {
            let block_count = if case % 2 == 0 { 1 + (case % 7) } else { 2 + (case % 8) };
            let rows = 1 + case % 3;
            let cols = block_count * 32;
            let data = blocks(&mut rng, rows * block_count);
            let words = pack(&data);
            let logical_bytes = rows * block_count * 18;
            for row in 0..rows {
                for col in 0..cols {
                    let base = (row * block_count + col / 32) * 18;
                    for byte_offset in [base, base + 2 + (col % 16)] {
                        if (byte_offset >> 2) >= words.len() { oob += 1; }
                    }
                }
            }
            let x: Vec<f32> = (0..cols).map(|_| rng.signed()).collect();
            let got = matvec_u32(&words, &x, rows, cols);
            let want = reference(&data, &x, rows, cols);
            for (a, b) in got.iter().zip(want) {
                err2 += (*a as f64 - b).powi(2);
                ref2 += b.powi(2);
            }
            reads += rows * cols;
            assert!(words.len() * 4 >= rows * block_count * 18);
            assert!(logical_bytes <= words.len() * 4);
            assert_eq!(reads, (0..=case).map(|i| {
                let bc = if i % 2 == 0 { 1 + (i % 7) } else { 2 + (i % 8) };
                (1 + i % 3) * bc * 32
            }).sum::<usize>());
        }
        let rel_l2 = (err2 / ref2).sqrt();
        println!("fixed-seed vectors=1000 relative_l2={rel_l2:.9e} OOB={oob}");
        assert!(rel_l2 <= 1.0e-5, "relative L2 error {rel_l2}");
        assert_eq!(oob, 0, "out-of-bounds word reads");
    }

    #[test]
    fn odd_even_blocks_shifted_scale_and_last_word_padding() {
        for count in [1usize, 2, 3, 4, 5] {
            let data = vec![Block { d: 0.5, qs: [0x87; 16] }; count];
            let words = pack(&data);
            assert_eq!(load_scale(&words, 0), 0.5);
            if count >= 2 { assert_eq!(load_scale(&words, 18), 0.5); }
            let logical_bytes = count * 18;
            assert_eq!(words.len(), (logical_bytes + 3) / 4);
            let final_word_last_logical_byte = load_byte(&words, logical_bytes - 1);
            assert_eq!(final_word_last_logical_byte, 0x87);
            assert!(words.len() * 4 - logical_bytes < 4);
        }
    }

    #[test]
    fn shader_has_no_forbidden_extensions_or_subgroups() {
        let shader = include_str!("../../matvec.comp");
        for forbidden in [
            "GL_EXT_shader_16bit_storage",
            "GL_EXT_shader_explicit_arithmetic_types_float16",
            "GL_KHR_shader_subgroup",
            "float16_t",
            "uint16_t",
            "subgroupAdd",
        ] {
            assert!(!shader.contains(forbidden), "forbidden token: {forbidden}");
        }
    }

    fn pack(blocks: &[Block]) -> Vec<u32> {
        let mut bytes = vec![0u8; blocks.len() * 18];
        for (i, block) in blocks.iter().enumerate() {
            let base = i * 18;
            bytes[base..base + 2].copy_from_slice(&encode_scale(block.d).to_le_bytes());
            bytes[base + 2..base + 18].copy_from_slice(&block.qs);
        }
        bytes.resize((bytes.len() + 3) & !3, 0);
        bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
    }
}
