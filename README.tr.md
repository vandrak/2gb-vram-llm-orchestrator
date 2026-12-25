<img src="docs/img/logo.svg" width="96" alt="2GB VRAM LLM orchestrator logosu">

# 2gb-vram-llm-orchestrator

[![Lisans: MIT](https://img.shields.io/badge/lisans-MIT-blue)](LICENSE) ![VRAM ≤ 1900 MiB](https://img.shields.io/badge/VRAM-%E2%89%A4%201900%20MiB-76B900) ![llama.cpp Vulkan](https://img.shields.io/badge/llama.cpp-Vulkan-AC162C) ![Rust std-only](https://img.shields.io/badge/rust-std--only-DEA584) [![Rust CI](https://github.com/vandrak/2gb-vram-llm-orchestrator/actions/workflows/rust.yml/badge.svg)](https://github.com/vandrak/2gb-vram-llm-orchestrator/actions/workflows/rust.yml) ![Python isteğe bağlı](https://img.shields.io/badge/python-optional%20stdlib-3776AB)

[English](README.md)

> **Kısaca:** Rust öncelikli kurulum ve 2014 yapımı 2 GB'lık bir GPU'da (GTX 850M, Linux + Vulkan) **1900 MiB VRAM tavanı** altında 5 model profili (4 metin modeli + 1 görsel-dil modeli) için ölçümler. `llama-swap` süreci kapattığı için boşta **0 MiB VRAM** (`33–34 °C`).

Birincil araçlar `rust/` altındaki sıfır bağımlılıklı Rust CLI ikilileri **`vram-fit`** (GGUF VRAM/aktarım planlayıcı) ve **`kv-handover-proxy`** (KV aktarım proxy'si); statik **v2.0.0** sürüm ikilileri olarak yayımlanır. Depoda 5 profilli `llama-swap` yapılandırması, `q4_0` KV önbelleği tekrar döngülerinin A/B ölçümü ve `systemd` birimleri bulunur. KV varsayılanı `q8_0`'dır; `q4_0` yalnız açık seçimle, uyarısı dikkate alınarak kullanılmalıdır. `src/` altındaki Python standart kütüphane betikleri yalnız **isteğe bağlı referans/yardımcı** olarak kalır.

![Model profili başına ölçülen VRAM (1900 MiB tavanı), KV önbelleği test sonuçları (f16 10/10, q8_0 10/10, q4_0 1/10) ve llama-swap yükleme-kapatma döngüsü](docs/img/overview.svg)

## Hızlı başlangıç: Rust statik ikilileri (v2.0.0)

`vram-fit` ve `kv-handover-proxy` yalnız Rust standart kütüphanesiyle derlenen, üçüncü taraf crate kullanmayan ikililerdir. Hazır v2.0.0 sürüm varlıklarını indirin ya da kaynaktan derleyin ve doğrudan çalıştırın — Python gerekmez.

```bash
# Linux x86_64 (statik musl)
base=https://github.com/vandrak/2gb-vram-llm-orchestrator/releases/download/v2.0.0
curl -LO "$base/vram-fit-v2.0.0-linux-x86_64-musl.tar.gz"
curl -LO "$base/kv-handover-proxy-v2.0.0-linux-x86_64-musl.tar.gz"
curl -LO "$base/SHA256SUMS.txt"
sha256sum -c SHA256SUMS.txt --ignore-missing
tar -xzf vram-fit-v2.0.0-linux-x86_64-musl.tar.gz
tar -xzf kv-handover-proxy-v2.0.0-linux-x86_64-musl.tar.gz
```

```powershell
# Windows x86_64 (+crt-static)
$base = "https://github.com/vandrak/2gb-vram-llm-orchestrator/releases/download/v2.0.0"
Invoke-WebRequest "$base/vram-fit-v2.0.0-windows-x86_64.zip" -OutFile vram-fit.zip
Invoke-WebRequest "$base/kv-handover-proxy-v2.0.0-windows-x86_64.zip" -OutFile kv-handover-proxy.zip
Invoke-WebRequest "$base/SHA256SUMS.txt" -OutFile SHA256SUMS.txt
Expand-Archive vram-fit.zip -DestinationPath .
Expand-Archive kv-handover-proxy.zip -DestinationPath .
```

Kaynaktan derlemek için: `cd rust && cargo build --release --locked` (kararlı Rust, harici crate yok).

```bash
# Bir GGUF için VRAM / aktarım planla (varsayılan: q8_0 KV; --ctv q4_0 uyarır)
./vram-fit MODEL.gguf --vram-mib 1920 --ctx 4096 --backend auto --format json

# KV aktarım proxy'sini çalıştır
./kv-handover-proxy --cuda-url http://127.0.0.1:8081 --vulkan-url http://127.0.0.1:8082
# GET /health -> {"status":"ok","service":"kv-handover-proxy"}
```

Sıradaki adım: `llama.cpp`'yi Vulkan ile derleyin (`-DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON`) ve `configs/llama-swap.example.yaml` dosyasını `~/.config/llama-swap/config.yaml` olarak kopyalayıp `/path/to/...` yollarını değiştirin. İsteğe bağlı Python referans yardımcısı: `python3 src/draft_and_patch.py --self-test` (`SELF_TEST OK` yazar).

## Yapay zekâ ajanınla kur

Aşağıdaki metni ajanınıza (Claude Code, Codex, Gemini CLI…) olduğu gibi yapıştırın:

```text
https://github.com/vandrak/2gb-vram-llm-orchestrator deposundaki kurulumu bu makineye uyarla.
1. Depoyu klonla ve README.tr.md ile docs/benchmarks.md'yi oku.
2. GPU'mu ve VRAM'imi öğren (nvidia-smi, yoksa vulkaninfo --summary) ve bana bildir.
3. configs/llama-swap.example.yaml'dan ~/.config/llama-swap/config.yaml için bir öneri hazırla:
   /path/to/... yollarını makinemdeki llama.cpp ve model dosyalarıyla doldur, -ngl ve KV önbellek
   türünü VRAM'ime göre seç (2 GB için ≤ 1900 MiB tavanı, q4_0 KV kullanma).
   Dosyayı yazmadan önce bana göster.
4. v2.0.0 statik Rust ikilileri `vram-fit` ve `kv-handover-proxy`'yi indir veya derle
   (README Hızlı başlangıç) ve `vram-fit`'i bir GGUF dosyamda --vram-mib 1920 ile çalıştır.
   Python `src/draft_and_patch.py --self-test` yalnız isteğe bağlı referanstır.
5. systemd birimlerini kurmadan, servis başlatmadan ve model indirmeden önce benden onay al.
```

Ajanlar için özet: [llms.txt](llms.txt).

## Donanım

- **Makine:** 2014 yapımı ASUS dizüstü (uç düğüm)
- **İşlemci:** Intel Core i5-4200H (Haswell, 2 çekirdek / 4 iş parçacığı)
- **GPU:** NVIDIA GeForce GTX 850M (2048 MiB VRAM, Maxwell)
- **Bellek:** 12 GiB DDR3
- **İşletim sistemi ve arka uç:** Linux, Vulkan ile derlenmiş `llama.cpp` (`Release`, `GGML_NATIVE=ON`, `GGML_CPU_REPACK=ON`)
- **VRAM tavanı:** `<= 1900 MiB` (ekran ve sürücü kararlılığı için ~148 MiB ayrılır)

---

## Düşük VRAM'de `llama-swap` neden süreç içi yönlendirmeden iyi?

2 GB VRAM'de birden çok modeli bellekte tutmak ya da süreç içinde dinamik boşaltmaya güvenmek Vulkan bellek parçalanmasına ve ani bellek yetersizliği (OOM) çökmelerine yol açabilir. Bu kurulum [`llama-swap`](https://github.com/mostlygeek/llama-swap)'i `exclusive: true` takas grubuyla `llama-server`'ın önüne koyar:

1. **Süreci işletim sistemi kapatır:** Model değiştiğinde ya da boşta kalma süresi (`ttl`, `120 sn`) dolduğunda `llama-server` alt süreci kapanır. Boşta VRAM **0 MiB** olur.
2. **Her modelin kendi ayarları:** Her profil kendi `-ngl`, bağlam uzunluğu (`-c`), iş parçacığı sayısı (`-t`) ve KV önbellek türünü (`--cache-type-k` / `--cache-type-v`) taşır.
3. **Boşta ısı yükü yok:** Süreç kapandığında GPU boşta **33–34 °C** ve **0 / 2048 MiB** VRAM'e iner.

```text
İstemci / orkestratör
        |
        v  (127.0.0.1:8080 üzerinde OpenAI uyumlu HTTP)
  [ llama-swap ]  <-- exclusive: true, ttl: 120s (boşta 0 MiB)
        |
        +---> coder-1.5b   (Q4_K_M, -ngl 99, f16 KV,  1243 MiB)
        +---> qwen3-1.7b   (Q4_K_M, -ngl 99, q8_0 KV, 1163 MiB)
        +---> lfm3-1.7b    (Q4_K_M, -ngl 99, f16 KV, ~1180 MiB)
        +---> patch-4b     (IQ3_M,  -ngl 22, q8_0 KV, 1751-1844 MiB)
        +---> vision-256m  (Q8_0,   -ngl 99, f16 KV,  < 1900 MiB)
```

---

## Ölçümler

### 1. Beş modelin VRAM bütçesi (`<= 1900 MiB`)

| Profil | Model / niceleme | `-ngl` | KV önbelleği | Bağlam | En yüksek VRAM | Not |
|---|---|---:|---|---:|---:|---|
| `coder-1.5b` | Qwen2.5-Coder 1.5B `Q4_K_M` | 99 | `f16` | 8192 | 1243 MiB | Hızlı taslak ve belirlenimci kodlama (`23,35 tok/sn`) |
| `qwen3-1.7b` | Qwen3 1.7B `Q4_K_M` | 99 | `q8_0` | 8192 | 1163 MiB | Bu profilde `f16` KV OOM riski taşır; `q8_0` güvenle sığar |
| `lfm3-1.7b` | LFM3 1.7B `Q4_K_M` | 99 | `f16` | 8192 | ~1180 MiB | Hibrit/yinelemeli model tabanı |
| `patch-4b` | DR-Tulu2 4B `IQ3_M` | 22 | `q8_0` | 8192 | 1751–1844 MiB | Kısmi aktarım (`-ngl 26` OOM verir); `4,01 tok/sn`, `48 °C` |
| `vision-256m` | SmolVLM2 256M `Q8_0` | 99 | `f16` | 8192 | < 1900 MiB | Küçük çok kipli model + `mmproj` |

### 2. Vulkan'da `q4_0` KV önbelleğinin tekrar döngüleri (`coder-1.5b`, `-c 8192`)

Vulkan'da `-c 8192` ile `q4_0` KV önbelleği `coder-1.5b`'de ağır tekrar döngülerine (`for for for...`) ve tek jetonluk erken durmalara yol açtı. 10 belirlenimci kodlama görevinde üç kollu A/B testi (`temperature=0`, `seed=42`, `ngram-mod` kapalı):

| KV önbelleği | Flash Attn | Geçen | Tekrar | Hız (tok/sn) | En yüksek VRAM |
|---|---|---:|---:|---:|---:|
| `f16` | kapalı / `auto` | **10 / 10** | 0 | **23,35** | 1243 MiB |
| `q8_0` | kapalı / `auto` | **10 / 10** | 0 | 22,82 / 22,79 | 1141 MiB |
| `q4_0` | kapalı / `auto` | 1 / 10 | 2 | 18,18 / 18,19 | 1085 MiB |

**Sonuç:** VRAM yetiyorsa `coder-1.5b` için `f16` KV önbelleği gerekli; bütçe darsa güvenli yedek `q8_0`. `q4_0` KV önbelleği kapalı.

### 3. `ngram-mod` ve gölge derleme ile terfi kuralı

- **`ngram-mod` spekülatif çözme:** `coder-1.5b`'de (`f16` KV) `%-0,6` ölçüldü (açık `23,22 tok/sn`, kapalı `23,37 tok/sn`, `10/10` birebir eşleşme). Kazanç `%+3` terfi eşiğini geçmediği için **kapalı** kaldı.
- **Gölge derleme:** Upstream `llama.cpp` sürümleri ayrı bir gölge klasörde derlenir ve eşli `llama-bench` (`-r 3`) ile ölçülür. `+69` commit'lik bir aday `%-0,08` (`pp d=0`), `%-0,13` (`pp d=2048`), `%-0,01` (`tg d=0`) ve `%+0,06` (`tg d=2048`) verdi; gölge derleme etkin ikili dosyaya dokunulmadan atıldı.

### 4. Isı ve boşta ölçümler

- **Boşta GPU:** `0 / 2048 MiB` VRAM, `%0` kullanım, **33–34 °C**
- **Etkin 4B kısmi aktarım (`-ngl 22`):** `~48 °C`

Yöntemin tamamı, düşük kaynaklı yalnız-CPU ONNX OCR değerlendirmesi dahil, [`docs/benchmarks.md`](docs/benchmarks.md)'de (İngilizce).

### 5. Standart kütüphaneli Rust araçları ve parite

`rust/` kasası üçüncü taraf bağımlılık olmadan `vram-fit` ve `kv-handover-proxy` araçlarını sağlar. Belgelenen Windows test düzeneğinde `vram-fit` süreç başlangıcı ve ayrıştırma ortancası **23,09 ms**, örneklenen en yüksek çalışma kümesi **3,8 MiB** ölçüldü; Python karşılığı **130,56 ms** ve **27,2 MiB** idi — **5,65 kat daha hızlı** ve **7,16 kat daha az bellek**, sonuç alanlarında **0 fark**. Rust ikili boyutları `vram-fit` için 192 KB, `kv-handover-proxy` için 268 KB. Rust testleri **23/23 PASS** (21 birim + 2 CLI), Python parite testleri **8/8 PASS**; `clippy` temiz. Bunlar yerel test düzeneği ölçümleridir, taşınabilir performans iddiası değildir. Ayrıntılar: [`rust/README.md`](rust/README.md).

![Yatay çubuk grafik: süreç başlangıcı ve GGUF ayrıştırma ortancası Python'da 130,56 ms, Rust'ta 23,09 ms (5,65 kat hızlı); örneklenen en yüksek çalışma kümesi 27,2 MiB'a karşı 3,8 MiB (7,16 kat düşük); Rust ikili boyutu vram-fit için 192 KB, kv-handover-proxy için 268 KB](docs/img/benchmark-rust.svg)

**v2.0.0 yenilikleri:**

- **Mimari-bağımsız GGUF planlama:** `vram-fit` artık `general.architecture` değerini (`llama`, `qwen2`, `qwen3`, `gemma2`, `deepseek2`) okur, katman başına `attention.head_count_kv` dizilerini (`U64Array`) kabul eder, kayan pencere modellerinde (`gemma2`) KV jetonlarını `attention.sliding_window` ile sınırlar, MLA KV boyutunu `attention.kv_lora_rank + attention.qk_rope_head_dim` üzerinden hesaplar (`deepseek2`) ve GGUF tensör türü 20'yi `"IQ4_NL"` olarak eşler (düzeltme). GGUF işleme kodu `gguf-parser-go` projesinin MIT lisanslı uyarlamasıdır.
- **`kv-handover-proxy` sağlık ucu ve TTL temizliği:** `GET /health` → `{"status":"ok","service":"kv-handover-proxy"}` ucu eklendi. `cleanup_stale_kv_dirs` yalnızca verilen TTL'den eski `kv-handover-*` geçici dosya/klasörlerini siler; yeni girdilere ve diğer dosyalara dokunmaz. Proxy, `llama-swap` projesinin MIT lisanslı uyarlamasıdır.
- **Hazır statik ikililer:** Her `v2.0.0` [Release](https://github.com/vandrak/2gb-vram-llm-orchestrator/releases/tag/v2.0.0) sürümü `vram-fit` ve `kv-handover-proxy` için Linux x86_64 (statik musl) ve Windows x86_64 (`+crt-static`) ikililerini `SHA256SUMS.txt` ile yayımlar. İş akışı `cargo build --release --locked` ile ve sıfır üçüncü taraf crate kullanarak derler.

`vram-fit` iki KV önbelleği için varsayılan olarak `q8_0` seçer. Açıkça `--ctv q4_0` verilirse gözlenen Vulkan tekrar döngüsü riski için uyarı verir. Python `draft_and_patch.py` öz testi `SELF_TEST OK` çıktısı verir; test kümesinde dört başarısızlık yolu testi bulunur.

#### Hazır v2.0.0 ikilileri

İndirme komutları (Linux x86_64 statik musl, Windows x86_64 `+crt-static`, `SHA256SUMS.txt`) ve kaynaktan derleme (`cd rust && cargo build --release --locked`) için yukarıdaki [Hızlı başlangıç: Rust statik ikilileri (v2.0.0)](#hızlı-başlangıç-rust-statik-ikilileri-v200) bölümüne bakın.

### 6. Ayrı ASUS CUDA/Vulkan gözlemleri

Ayrı raporlanan ASUS GTX 850M (`sm_50`, `llama.cpp` `e922afc`) üzerinde CUDA istem işleme hızı `coder-1.5b` için 5,83 kat, `qwen35-4b-iq3-cuda` için 5,95 kat ölçüldü; üretim hızı sırasıyla 0,97 ve 1,02 kattı. `minicpm5-2b` Vulkan'da kaldı: istem hızı 4,12 kat olsa da üretim hızı 0,92 kattı. Bunlar donanıma özgü gözlemlerdir; deponun varsayılan arka uç önerisi değildir. Kaynak notlar [`rust/README.md`](rust/README.md)'de özetlenmiştir.

---

## Depo içeriği

```text
.
├── .gitignore
├── LICENSE
├── README.md / README.tr.md
├── configs/
│   └── llama-swap.example.yaml   # 5 profilli 2 GB VRAM llama-swap şablonu
├── docs/
│   └── benchmarks.md             # KV önbelleği, VRAM bütçesi, gölge derleme ve CPU OCR yöntemi
├── rust/                         # std-only vram-fit ve kv-handover-proxy araçları
├── src/
│   └── draft_and_patch.py        # Yalnız stdlib: taslak-ve-yama ve çok adaylı hakem iskeleti
└── systemd/
    ├── edge-health.py            # Salt okunur hafif HTTP /health yoklaması
    ├── edge-health.service       # edge-health.py için kullanıcı systemd birimi
    ├── llama-swap.service        # llama-swap için kullanıcı systemd birimi
    ├── shadow-eval.service       # Haftalık değerlendirme birimi (varsayılan DRY-RUN)
    └── shadow-eval.timer         # Haftalık systemd zamanlayıcısı
```

---

## 2 GB / 4 GB VRAM için ayar ve kurulum

1. **`llama.cpp`'yi Vulkan ile derleyin (destekleniyorsa CUDA ile):**
   Kısmi aktarılan katmanların (`-ngl < 99`) CPU'da verimli çalışması için yerel CPU bayraklarını açın (`-DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON`).
2. **`llama-swap`'i yapılandırın:**
   `configs/llama-swap.example.yaml`'ı `~/.config/llama-swap/config.yaml`'a kopyalayın ve `/path/to/...` yollarını kendi ikili dosya, model ve önbellek yollarınızla değiştirin.
   - **2 GB VRAM** için `<= 1900 MiB` tavanını koruyun (4B IQ3_M için `-ngl 22`, `q8_0` ya da `f16` KV).
   - **4 GB VRAM** için 4B–7B modellerde `-ngl`'yi yükseltebilir, daha çok profilde `f16` KV kullanabilirsiniz; parçalanmayı önlemek için `exclusive: true` kalsın.
3. **Kullanıcı systemd birimlerini kurun (isteğe bağlı):**
   `systemd/` altındaki birimleri `~/.config/systemd/user/`'a kopyalayın, yolları düzeltin ve çalıştırın:
   ```bash
   systemctl --user daemon-reload
   systemctl --user enable --now llama-swap.service edge-health.service
   ```
4. **Rust planlayıcısını çevrimdışı doğrulayın:**
   ```bash
   ./vram-fit MODEL.gguf --vram-mib 1920 --ctx 4096 --backend auto --format json
   ./kv-handover-proxy --help
   ```
   İsteğe bağlı Python referans yardımcısı (gerekli değil): `python3 src/draft_and_patch.py --self-test` çıktısı `SELF_TEST OK draft_and_patch=patch(patch-4b) arbiter_candidate=1`.
5. **Sağlık yoklamasını kontrol edin (`GET http://127.0.0.1:8081/health`):** yanıt `llama_swap` birim durumunu, port bilgisini, boş diski ve GPU sıcaklık/VRAM değerlerini JSON olarak verir. Örnek yanıt [README.md](README.md)'de.

---

## Sık Sorulan Sorular

**Birkaç yerel model 2 GB VRAM'li bir GPU'yu paylaşabilir mi?**
Evet, sırayla: `exclusive: true` gruplu `llama-swap` ve 120 sn boşta kalma süresi (`ttl`). Süreç kapandığında boşta VRAM `0 / 2048 MiB`'e döner.

**`coder-1.5b`'de `q4_0` KV önbelleği Vulkan'da neden başarısız oldu?**
10 görevlik belirlenimci kodlama testinde (`-c 8192`, `temperature=0`, `seed=42`) `q4_0` tekrar döngüleri ve erken durmalarla 1/10 geçti. `f16` (1243 MiB) ve `q8_0` (1141 MiB) ikisi de 10/10 geçti.

**4 GB VRAM'li GPU'larda çalışır mı?**
Ölçülmedi. Aynı düzen geçerli olmalı; `-ngl`'yi yükseltmeye ya da daha çok profilde `f16` KV kullanmaya yer kalır. 4 GB'ta denediyseniz [donanım sonucu](https://github.com/vandrak/2gb-vram-llm-orchestrator/issues/new?template=donanim-sonucu.yml) paylaşın.

## Katkı

Kendi düşük VRAM'li GPU'nuzda ölçtüyseniz [donanım sonucu formunu](https://github.com/vandrak/2gb-vram-llm-orchestrator/issues/new?template=donanim-sonucu.yml) doldurun; farklı kartlardan gelen ölçümler tabloya eklenir. Ayrıntı: [CONTRIBUTING.md](CONTRIBUTING.md), ajanlar için [AGENTS.md](AGENTS.md).

## İlgili projeler

Buradaki yerel ajanların yanında GPU ve model çağrısı olmadan çalışırlar:

- [turkcelint](https://github.com/vandrak/turkcelint): Türkçe bir yeniden yazımın sayılarını, tarihlerini, olumsuzluklarını ve koşullarını koruyup korumadığını denetler. Yeniden yazımı küçük bir yerel model yaptığında işe yarar.
- [turkce-tetik](https://github.com/vandrak/turkce-tetik): Türkçe istemleri, model çağrılmadan önce yerel kurallarla uygun ajan skill'ine yönlendirir.

## Geliştiren

[Süleyman Arif Gürü](https://www.sektorpostasi.com/yazarlar/suleyman-arif-guru/), dijital pazarlama ve SEO uzmanı. Türkçe SEO, yapay zekâ araması ve ölçümleme üzerine yazılarını [Sektör Postası](https://www.sektorpostasi.com/)'nda yayımlıyor; diğer araçları için [github.com/vandrak](https://github.com/vandrak).

## Lisans

[MIT Lisansı](LICENSE) © 2026 vandrak. Kodu ticari projeler dahil özgürce kullanabilir, değiştirebilir ve dağıtabilirsiniz; telif ve lisans bildirimini korumanız yeterli. Yazılım "olduğu gibi", garantisiz sunulur.
