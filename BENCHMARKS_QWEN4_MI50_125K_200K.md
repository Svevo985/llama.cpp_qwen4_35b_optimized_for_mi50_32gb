# Benchmark Qwen4-35B-A3B (`UD-Q4_K_XL`) su AMD Radeon Instinct MI50 32GB (`gfx906`) — 125k & 200k Context

## Hardware & Configurazione (Zero Compromessi di Accuratezza)
- **GPU**: AMD Radeon Instinct MI50 32GB HBM2 (`gfx906`, 60 CU, 1 TB/s) — ROCm / HIP
- **Modello**: `Qwen4-35B-A3B-UD-Q4_K_XL` (40 layer trunk: 30 GDN SSM + 10 QSA Full Attention `GQA=8, D=256`, + 1 layer MTP draft, 256 expert / 8 attivi)
- **Vision**: `mmproj-BF16.gguf` attivo live su `:8085`
- **KV Cache**: `-ctk q8_0 -ctv q8_0` (nessun degrado Q4_0), `--n-cpu-moe 0` (100% GPU), `indexer_top_k=2048` invariato
- **Speculative Decoding**: `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1 --spec-draft-p-min 0.05 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0`
- **Gate di Accuratezza**: verifica automatica su output golden (`C0_200k_golden.json`, `T=0`, `seed=42`, prompt reale da `199.033` token)

---

## Progressione Completa a 125k Contesto (`--ctx-size 131072`)

| Milestone | Ottimizzazione | Mediana Decode (t/s) | Note |
| :--- | :--- | :---: | :--- |
| Baseline iniziale | `llama.cpp` + Qwen4 PR #33626 + `ornith-mi50` | `43.49` | `N_CPU_MOE=0`, `q8_0/q8_0` |
| `B1–B5v2` | `fattn-vec` sparse MTP, `B4` gather_pooled/indexer/top-k, `B3v2` mHC/RMSNorm fusion, `B5v2` wave64 small-K `mmvq` + fast `draft-mtp` | **`60.47`** | **`+16.98 t/s` (+39.0%)**, `PASS` |

---

## Progressione Completa a 200k Contesto (`--ctx-size 204800`, `199.033` token di prompt reali)

| Milestone | Commit | Mediana Decode 200k | Run 1 / Peak / Floor | Sampling Reale (`T=1.0, top_k=20`) | Prompt Processing | Ciclo Hardware (`ms/cycle`) | Gate Accuratezza |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C0` (no MTP) | `014dd4495` | `45.47 t/s` | — | — | `~740 t/s` | — | Golden |
| `C3` (`draft-mtp n_max=2`) | `014dd4495` | `63.11 t/s` | `63.11 / 64.99 / 56.18` | `46.70 t/s` | `~740 t/s` | `38.60 ms` | **PASS** |
| **`+ D1`** (60-CU Radix Top-K HIP-Graph-safe) | `4af75ec` | **`67.11 t/s`** | `67.11 / 81.35 / 64.32` | `49.82 t/s` | `743.19 t/s` | `36.13 ms` (`-2.47 ms`) | **PASS (`444/444`)** |
| **`+ C2C3 + C1v2 + D3`** (Direct Compact + GQA-4 Sparse `Q8_0` FA + Q8 Indirect Indexer + Batched MMVQ) | `25e107a` | **`69.97 t/s`** | `71.82 / 71.82 / 66.58` | `52.60 t/s` | `739.55 t/s` | `33.74 ms` (`-2.39 ms`) | **PASS** |
| **`+ E1 + E2`** (Wave64 Lockstep Direct Compact + Micro-Fusioni Exact) | `3173431` | `69.08 t/s` | `69.08 / 69.21 / 65.87` | **`60.21 t/s`** | `743.43 t/s` | `33.45 ms` (`-0.29 ms`) | **PASS** |
| **`+ E3` Mega-Fusion Bit-Exact** (PLE 7-op, Strided GDN/SIGMOID, MoE In-Place, ADD3) | `184a94c` | **`75.26 t/s`** | **`75.26 / 87.99 / 75.17`** | **`56.59 t/s`** | **`746.80 t/s`** | **`32.43 ms` (`-6.17 ms` tot.)** | **PASS** |

---

## Dettaglio Tecnico delle Ottimizzazioni 200k (100% Bit-Exact / Zero Perdita di Accuratezza)

1. **`D1` — Multi-CU Radix Top-K HIP-Graph-Safe (`top-k.cu`)**:
   - Sostituisce il singolo blocco su 1 CU per i vettori QSA lunghi (`ncols >= 4096 && k >= 64`, lasciando intatto il router MoE `256 -> 8`) con una pipeline 4-kernel su tutte le 60 CU (istogramma 11-bit + filtro + refine 21-bit + tie-breaker deterministico 6-bit su indice di colonna minore) con buffer `static __device__` BSS (zero `cudaMalloc`/`cudaMemset`, 100% compatibile con HIP Graph).
   - Taglia i 10 layer QSA `TOP_K` da `3.14 ms → 0.80 ms` (`-2.34 ms/ciclo`).

2. **`C2C3` — Direct Top-K Compact + GQA-4 Sparse `Q8_0` FlashAttention (`fattn-gqa-vec.cuh`, `fattn-vec.cuh`, `fattn.cuh`, `fusion.cu`, `ggml-cuda.cu`)**:
   - Elimina completamente il roundtrip da `28.7 MB/step` della maschera densa F16 (`FILL(keep=0)` + `TOP_K_MASK` + `compact_phase1/2` + 983k letture maschera F16 in `fattn-vec`), svolgendo il wrapper `GGML_OP_RESHAPE` e compattando direttamente i `<= 512` blocchi in LDS con bitonic sort wave64 lockstep (`45 → 15` barriere).
   - Kernel dedicato GQA-4 Sparse `Q8_0/Q8_0` (`D=256`, `SPLIT_K=15` = 60/120/180/240 blocchi, multiplo esatto delle 60 CU della MI50) che legge ogni riga `K`/`V` una sola volta per 4 teste Q usando `__builtin_amdgcn_sdot4` e `exp2f` hardware (`v_exp_f32`).
   - Taglia i 10 layer `FLASH_ATTN_EXT` + `TOP_K_MASK` da `~2.93 ms → 1.22 ms`.

3. **`C1_v2` — Zero-Copy Q8_0 Indirect Lightning Indexer (`lightning-indexer.cu`, `fusion.cu`)**:
   - Fonde `GET_ROWS(Q8_0) -> RESHAPE -> FILL(weights) -> LIGHTNING_INDEXER` eliminando le 10 `GET_ROWS` da 50k blocchi per step (`0 / 268.800` diff, `max_diff = 0.0` verificato live).

4. **`D3` — Batched MMVQ `gfx906` (`mmvq.cu`)**:
   - Estende `small_k` (`nwarps=1`, zero wave64 inattivi / barriere LDS) e `halve_iters` (`nwarps=4` su `Q8_0` small-N large-K) da `ncols_dst == 1` a `ncols_dst = 2..4` (percorso `verify` MTP `ne1 = 3`).

5. **`E1 + E2 + E3` — Qwen4 Mega-Fusion Bit-Exact (`fusion.cu`, `fattn-gqa-vec.cuh`)**:
   - Elimina ~400 lanci di micro-kernel FP32 per step senza alcuna approssimazione matematica (`__fadd_rn`, `__fmul_rn`, `ggml_cuda_op_silu_single`, `log1pf(expf(x))`):
     - `80×` mHC `SCALE -> VIEW -> SILU` (dual output)
     - `40×` MoE shared expert `SIGMOID -> MUL -> ADD` (in-place safe su `moe_out`/`shexp`)
     - `30×` GDN strided `ADD -> SOFTPLUS -> MUL` (supporto diretto `alpha` `GGML_OP_VIEW` non contiguo)
     - `40×` strided `SIGMOID(VIEW) -> MUL` (30× GDN + 10× QSA)
     - `1×` PLE gate 7-op (`SCALE -> SGN -> ABS -> CLAMP -> SQRT -> MUL -> SIGMOID`)
     - `39×` 3-way residual `ADD(ADD(a, b), c)` vettorizzato `float4`.
   - **Nota architetturale (`D0` scartata)**: la patch `D0` (KV-only catch-up) è stata definitivamente archiviata dopo verifica sperimentale (rallentamento per latenza sincronizzazione/PCIe).

---

## Risultato Finale Live
- **Mediana 200k**: **`75.26 t/s`** (`+12.15 t/s` vs `63.11 t/s` baseline MTP, **`+31.77 t/s`** vs `43.49 t/s` di partenza)
- **Picco 200k**: **`87.99 t/s`** | **Floor 200k**: **`75.17 t/s`** | **Sampling Reale**: **`56.59–60.21 t/s`**
- **VRAM MI50**: `29.85 / 34.34 GB` (`204.800` ctx + `Q8_0` KV + MTP + Vision)
