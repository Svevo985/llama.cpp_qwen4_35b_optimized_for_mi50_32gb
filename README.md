# llama.cpp â€” Qwen4-35B-A3B Ottimizzato per AMD Radeon Instinct MI50 32GB (`gfx906`)

Fork di produzione di [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (con supporto Qwen4 PR #33626 e base `gfx906` `ornith-mi50`) ottimizzato a livello di kernel HIP/CUDA per massimizzare il throughput di **`Qwen4-35B-A3B-UD-Q4_K_XL`** fino a **204.800 token di contesto** su singola GPU **AMD Radeon Instinct MI50 32GB HBM2 (`gfx906`, 60 CU)** con **zero perdita di accuratezza o luciditÃ **.

---

## Risultati Raggiunti: dalla Baseline al Record Finale

Tutte le misure sono eseguite con configurazione ad **alta precisione invariata**:
- **Modello**: `Qwen4-35B-A3B-UD-Q4_K_XL` (40 layer trunk: 30 GDN SSM + 10 QSA Full Attention `GQA=8, D=256` + 1 layer MTP draft)
- **KV Cache**: `-ctk q8_0 -ctv q8_0` (nessun degrado Q4_0), `--n-cpu-moe 0` (100% GPU), `indexer_top_k=2048` invariato
- **Speculative Decoding**: `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1 --spec-draft-p-min 0.05 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0`
- **Vision**: `mmproj-BF16.gguf` supportato e testato live su `:8085`

### Progressione a 125k Contesto (`--ctx-size 131072`)

| Fase | Ottimizzazione | Mediana Decode | Incremento |
| :--- | :--- | :---: | :---: |
| **Baseline iniziale** | `llama.cpp` + Qwen4 PR #33626 + `ornith-mi50` | **`43.49 t/s`** | â€” |
| **Fase B (`B1â€“B5v2`)** | `fattn-vec` sparse MTP (`Q->ne[1]<=4`), `B4` fast `gather_pooled`/indexer/top-k, `B3v2` mHC `2*sigmoid` & `gated_rms_norm`, `B5v2` wave64 small-K `mmvq`/`moe` + fast `draft-mtp` | **`60.47 t/s`** | **`+16.98 t/s` (`+39.0%`)** |

### Progressione a 200k Contesto (`--ctx-size 204800`, `199.033` token reali)

| Fase | Ottimizzazione | Mediana 200k | Run 1 / Picco / Floor | Sampling (`T=1.0, top_k=20`) | Prompt Processing | Ciclo GPU (`ms/cycle`) | Accuratezza (`C0` golden) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C0` Baseline (no MTP)** | Senza speculative decoding | `45.47 t/s` | â€” | â€” | `~740 t/s` | â€” | Golden ref |
| **`C3` Baseline MTP** | `draft-mtp n_max=2` su base `B5v2` | `63.11 t/s` | `63.11 / 64.99 / 56.18` | `46.70 t/s` | `~740 t/s` | `38.60 ms` | PASS |
| **`+ D1`** | Multi-CU Radix Top-K (60 CU, HIP-Graph-safe) | `67.11 t/s` | `67.11 / 81.35 / 64.32` | `49.82 t/s` | `743.19 t/s` | `36.13 ms` (`-2.47 ms`) | **PASS (`444/444`)** |
| **`+ C2C3 + C1v2 + D3`** | Direct Top-K Compact + GQA-4 Sparse `Q8_0` FA + Q8 Indirect Indexer + Batched MMVQ | `69.97 t/s` | `71.82 / 71.82 / 66.58` | `52.60 t/s` | `739.55 t/s` | `33.74 ms` (`-2.39 ms`) | **PASS** |
| **`+ E1 + E2`** | Wave64 Lockstep Direct Compact + Micro-Fusioni Exact | `69.08 t/s` | `69.08 / 69.21 / 65.87` | **`60.21 t/s`** | `743.43 t/s` | `33.45 ms` (`-0.29 ms`) | **PASS** |
| **`+ E3` (Produzione)** | **Qwen4 Mega-Fusion Bit-Exact (~400 lanci/step eliminati)** | **`75.26 t/s`** | **`75.26 / 87.99 / 75.17`** | **`56.59 t/s`** | **`746.80 t/s`** | **`32.43 ms` (`-6.17 ms` tot.)** | **PASS** |

### Prova del 9 Reale su Server Live (194k Contesto, `9.150` Token Generati, Vision `mmproj-BF16` Attivo)

Test eseguito via `/v1/chat/completions` caricando **27 file sorgenti C++/HIP reali** del repository (`193.756` token unici, zero testo ripetuto) con **3 aghi tecnici iniettati al 10%, 50% e 90%** del contesto:

| Task Reale (~194.000 token di contesto) | Temp | Token Generati | VelocitÃ  Reale Sostenuta | Draft MTP (`mean_len`) | Ciclo GPU | Verifica Oggettiva |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **T1 â€” Multi-Needle (20k/100k/180k) + Calcolo + C++20 Bugfix** | `0.2` | `2.455` tok (`33.75s`) | **`72.71 t/s`** | `72.8%` (`2.46`) | `33.78 ms` | **5/5 aghi & bug trovati** (`17`, `21750`, `30000`, shift UB, `attempt<0`) + **compilato & eseguito `g++ -std=c++20`: `CPP_TESTS_PASSED`** |
| **T2 â€” `ThreadSafeTTLLRUCache` O(1) Python da zero (no `OrderedDict`, `RLock`, 4 thread)** | `0.2` | `3.695` tok (`50.71s`) | **`72.85 t/s`** | `73.5%` (`2.47`) | `33.89 ms` | **Eseguito con `python3`: `ALL_TESTS_PASSED` (`rc=0`)** su eviction LRU, refresh `get`, fake-clock TTL, `capacity=1`, stress 4 thread |
| **T3 â€” Analisi Architetturale in Italiano su `fattn-gqa-vec.cuh` (MI50 `gfx906`)** | `0.6` | `3.000` tok (`49.50s`) | **`60.58 t/s`** | `52.3%` (`2.05`) | `33.77 ms` | **4/4 check tecnici PASS** (`wave64`, `60 CU`, `SPLIT_K=15`, `LOG2E/exp2`, `__ballot`/`__popcll`) |

- **Prompt Processing su 193.946 token reali**: `735.69 t/s` (`263.6 s`)
- **Telemetria MI50 sotto carico continuo**: VRAM `31.20 / 34.34 GB`, temperature `66Â°C` edge / `72Â°C` junction / `66Â°C` HBM2 â€” **zero throttling termico**.

---

## Cosa Abbiamo Fatto per Arrivarci (Architettura delle Ottimizzazioni)

Ogni singola ottimizzazione Ã¨ **matematicamente equivalente (bit-exact / IEEE-754)** e compatibile con **HIP Graph**:

1. **Fase B (`B1â€“B5v2`) â€” Fondamenta MI50 `gfx906` (`43.49 â†’ 60.47 t/s` @ 125k)**:
   - **`fattn-vec` sparse multi-query (`Q->ne[1] <= 4`)**: abilita la FlashAttention vettoriale sparsa anche nel verify MTP (`ne1=3`).
   - **`B4`**: kernel dedicato per `gather_pooled`, parallelizzazione del `lightning-indexer` su `N_Q` e `top-k` single-block veloce.
   - **`B3v2`**: fusione vettorizzata `2*sigmoid` su `mHC` (`DSV4_HC_POST`) e `gated_rms_norm` strided per GDN.
   - **`B5v2`**: tuning `MMVQ` wave64 per `small_k` (`nwarps=1`, eliminazione secondo warp inattivo e barriere LDS) + `draft-mtp` con graph lock & persistenza HIP Graph.

2. **`D1` â€” Multi-CU Radix Top-K HIP-Graph-Safe (`top-k.cu`, `+4.00 t/s` @ 200k)**:
   - Sostituisce il singolo blocco su 1 CU per i vettori QSA lunghi (`ncols >= 4096 && k >= 64`, lasciando invariato il router MoE `256 -> 8`) con una pipeline 4-kernel su tutte le **60 CU** (istogramma 11-bit + filtro + refine 21-bit + tie-breaker deterministico 6-bit su indice di colonna minore) usando buffer `static __device__` BSS (zero `cudaMalloc`/`cudaMemset`).
   - Riduce `TOP_K` sui 10 layer QSA da **`3.14 ms â†’ 0.80 ms`**.

3. **`C2C3` â€” Direct Top-K Compact + GQA-4 Sparse `Q8_0` FlashAttention (`fattn-gqa-vec.cuh`, `fattn-vec.cuh`, `fattn.cuh`, `fusion.cu`, `ggml-cuda.cu`)**:
   - **Eliminazione roundtrip maschera F16 (`28.7 MB/step`)**: svolge il wrapper `GGML_OP_RESHAPE`, salta `FILL(keep=0)` e `TOP_K_MASK` quando l'unico consumer Ã¨ `FLASH_ATTN_EXT`, mantiene vivi `top_k`/`score`/`blocks`/`extra` in `ggml_gallocr` (`add_alloc_dep`) e compatta direttamente i `<= 512` blocchi in LDS con bitonic sort **wave64 lockstep** (`45 â†’ 15` barriere `__syncthreads()`).
   - **Kernel GQA-4 Sparse `Q8_0/Q8_0` (`D=256, SPLIT_K=15`)**: elabora 4 teste Q per blocco leggendo ogni riga `K`/`V` una sola volta per 4 teste con `__builtin_amdgcn_sdot4` e `exp2f` hardware (`v_exp_f32`, con `LOG2E` assorbito su `q_d[g]` dopo la quantizzazione `Q8_1`). `SPLIT_K=15` genera `60/120/180/240` blocchi per `n_queries=1..4` (multiplo esatto delle 60 CU della MI50).
   - Riduce `FLASH_ATTN_EXT` + `TOP_K_MASK` da **`~2.93 ms â†’ 1.22 ms`**.

4. **`C1_v2` â€” Zero-Copy `Q8_0` Indirect Lightning Indexer (`lightning-indexer.cu`, `fusion.cu`)**:
   - Fonde `GET_ROWS(Q8_0) â†’ RESHAPE â†’ FILL(weights) â†’ LIGHTNING_INDEXER` eliminando le 10 `GET_ROWS` da 50k blocchi per step (`0 / 268.800` diff verificato live su GPU, `-0.53 ms/ciclo`).

5. **`D3` â€” Batched MMVQ `gfx906` (`mmvq.cu`)**:
   - Estende `small_k` (`nwarps=1`) e `halve_iters` (`nwarps=4` su `Q8_0` small-N large-K) da `ncols_dst == 1` a `ncols_dst = 2..4` per accelerare il percorso `verify` MTP (`ne1=3`).

6. **`E1 + E2 + E3` â€” Qwen4 Mega-Fusion Bit-Exact (`fusion.cu`, `fattn-gqa-vec.cuh`)**:
   - Elimina **~400 lanci di micro-kernel FP32/step** preservando esattamente l'aritmetica IEEE-754 (`__fadd_rn`, `__fmul_rn`, `ggml_cuda_op_silu_single`, `log1pf(expf(x))`):
     - `80Ã—` mHC `SCALE â†’ VIEW â†’ SILU` (dual output)
     - `40Ã—` MoE shared expert `SIGMOID â†’ MUL â†’ ADD` (in-place safe su `moe_out`/`shexp`)
     - `30Ã—` GDN strided `ADD â†’ SOFTPLUS â†’ MUL` (supporto `VIEW` non contiguo su `alpha`)
     - `40Ã—` strided `SIGMOID(VIEW) â†’ MUL` (30Ã— GDN + 10Ã— QSA)
     - `1Ã—` PLE gate 7-op (`SCALE â†’ SGN â†’ ABS â†’ CLAMP â†’ SQRT â†’ MUL â†’ SIGMOID`)
     - `39Ã—` residual 3-way `ADD(ADD(a, b), c)` vettorizzato `float4`.

> **Nota architetturale (`D0` archiviata)**: una patch sperimentale `D0` (KV-only catch-up) Ã¨ stata testata e definitivamente scartata perchÃ© l'overhead di sincronizzazione/PCIe rallentava l'esecuzione rispetto al guadagno teorico.

---

## ApplicabilitÃ  ad Altri Modelli (MoE & Densi su MI50 `gfx906`)

- **Valide per TUTTI i modelli (Densi & MoE su MI50 `gfx906`)**:
  - `MMVQ` wave64 `small_k` + `halve_iters` (`B5v2` + `D3`, sia `ncols=1` sia `ncols=2..4` per speculative decoding)
  - HIP Graph lock / persist / multi-batch / fast graph update
  - `fattn-gqa-vec` (`Q4_0` dense) + `fattn-vec` sparse & fusioni generiche (`ADD3`, strided `SIGMOID â†’ MUL`, `RMS_NORM â†’ MUL â†’ SIGMOID â†’ MUL`)
- **Valide per altri MoE con Shared Expert / Gated DeltaNet (es. Qwen3-Next / Qwen3.5 / DeepSeek-like)**:
  - Fusione `MoE shared expert SIGMOID â†’ MUL â†’ ADD` (`40Ã—`)
  - Fusioni Gated DeltaNet (`ADD â†’ SOFTPLUS â†’ MUL` strided, `gated_rms_norm`)
- **Specifiche per Qwen4 / architetture con QSA + Lightning Indexer + mHC**:
  - `D1` (Radix Top-K 60 CU su pool `>= 4096`), `C1_v2` (Q8 Indirect Lightning Indexer), `C2C3` (Direct Top-K Compact + GQA-4 Sparse `Q8_0` FA `D=256`), `E2/E3` mHC `SCALE â†’ VIEW â†’ SILU` e PLE 7-op.
  - Tutte le ottimizzazioni sono protette da predicati strutturali rigorosi (e variabili `GGML_MI50_OPT_*`): sugli altri modelli non interferiscono mai e attivano solo i percorsi compatibili.

---

## Build & Run di Produzione su AMD MI50 (`gfx906`)

```bash
cmake -B build-rocm \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx906 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP_NO_VMM=ON
cmake --build build-rocm --target llama-server -j8
```

Variabili d'ambiente consigliate in produzione (tutte attive di default sui nuovi percorsi):
```bash
export GGML_MI50_OPT_GRAPH_LOCK=1
export GGML_MI50_OPT_GRAPH_MULTI_BATCH=1
export GGML_MI50_OPT_SPEC_GRAPH=1
export GGML_MI50_OPT_HIP_GRAPH_PERSIST=1
export GGML_MI50_OPT_GRAPH_REPLAY=1
export GGML_MI50_OPT_FAST_GRAPH_UPDATE=1
export GGML_MI50_OPT_FA_VEC_FORCE=1
export GGML_MI50_OPT_FA_GQA_VEC=1
export GGML_MI50_OPT_GQA4_SPARSE_Q8=1
export GGML_MI50_OPT_Q4_MICRO_FUSION=1
export GGML_MI50_OPT_MTP_SHARE_OUTPUT=1
export GGML_MI50_OPT_PREFILL_DRAFT_SKIP=1
```

Avvio consigliato a 200k contesto con Vision e `draft-mtp`:
```bash
./build-rocm/bin/llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj mmproj-BF16.gguf \
  --ctx-size 204800 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  --n-cpu-moe 0 -b 2048 -ub 2048 --repeat-penalty 1.0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1 --spec-draft-p-min 0.05 \
  --spec-draft-ngl 99 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 --spec-draft-n-ubatch 128 \
  --host 0.0.0.0 --port 8085
```

---

Basato su [llama.cpp](https://github.com/ggml-org/llama.cpp) (licenza MIT).
