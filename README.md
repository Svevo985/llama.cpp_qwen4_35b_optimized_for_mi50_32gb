# llama.cpp Qwen4-35B-A3B Ottimizzato per AMD Radeon Instinct MI50 32GB (`gfx906`) , from 45.47t/s -> 75.26t/s in decode

Fork di produzione di [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (con supporto Qwen4 PR #33626 e base `gfx906` `ornith-mi50`) ottimizzato a livello di kernel HIP/CUDA per massimizzare il throughput di **`Qwen4-35B-A3B-UD-Q4_K_XL`** fino a **204.800 token di contesto** su singola GPU **AMD Radeon Instinct MI50 32GB HBM2 (`gfx906`, 60 CU)** con **zero perdita di accuratezza o lucidità**.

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
| **Baseline iniziale** | `llama.cpp` + Qwen4 PR #33626 + `ornith-mi50` | **`43.49 t/s`** | — |
| **Fase B (`B1–B5v2`)** | `fattn-vec` sparse MTP (`Q->ne[1]<=4`), `B4` fast `gather_pooled`/indexer/top-k, `B3v2` mHC `2*sigmoid` & `gated_rms_norm`, `B5v2` wave64 small-K `mmvq`/`moe` + fast `draft-mtp` | **`60.47 t/s`** | **`+16.98 t/s` (`+39.0%`)** |

### Progressione a 200k Contesto (`--ctx-size 204800`, `199.033` token reali)

| Fase | Ottimizzazione | Mediana 200k | Run 1 / Picco / Floor | Sampling (`T=1.0, top_k=20`) | Prompt Processing | Ciclo GPU (`ms/cycle`) | Accuratezza (`C0` golden) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C0` Baseline (no MTP)** | Senza speculative decoding | `45.47 t/s` | — | — | `~740 t/s` | — | Golden ref |
| **`C3` Baseline MTP** | `draft-mtp n_max=2` su base `B5v2` | `63.11 t/s` | `63.11 / 64.99 / 56.18` | `46.70 t/s` | `~740 t/s` | `38.60 ms` | PASS |
| **`+ D1`** | Multi-CU Radix Top-K (60 CU, HIP-Graph-safe) | `67.11 t/s` | `67.11 / 81.35 / 64.32` | `49.82 t/s` | `743.19 t/s` | `36.13 ms` (`-2.47 ms`) | **PASS (`444/444`)** |
| **`+ C2C3 + C1v2 + D3`** | Direct Top-K Compact + GQA-4 Sparse `Q8_0` FA + Q8 Indirect Indexer + Batched MMVQ | `69.97 t/s` | `71.82 / 71.82 / 66.58` | `52.60 t/s` | `739.55 t/s` | `33.74 ms` (`-2.39 ms`) | **PASS** |
| **`+ E1 + E2`** | Wave64 Lockstep Direct Compact + Micro-Fusioni Exact | `69.08 t/s` | `69.08 / 69.21 / 65.87` | **`60.21 t/s`** | `743.43 t/s` | `33.45 ms` (`-0.29 ms`) | **PASS** |
| **`+ E3` (Produzione)** | **Qwen4 Mega-Fusion Bit-Exact (~400 lanci/step eliminati)** | **`75.26 t/s`** | **`75.26 / 87.99 / 75.17`** | **`56.59 t/s`** | **`746.80 t/s`** | **`32.43 ms` (`-6.17 ms` tot.)** | **PASS** |

### Prova del 9 Reale su Server Live (194k Contesto, `9.150` Token Generati, Vision `mmproj-BF16` Attivo)

Test eseguito via `/v1/chat/completions` caricando **27 file sorgenti C++/HIP reali** del repository (`193.756` token unici, zero testo ripetuto) con **3 aghi tecnici iniettati al 10%, 50% e 90%** del contesto:

| Task Reale (~194.000 token di contesto) | Temp | Token Generati | Velocità Reale Sostenuta | Draft MTP (`mean_len`) | Ciclo GPU | Verifica Oggettiva |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **T1 — Multi-Needle (20k/100k/180k) + Calcolo + C++20 Bugfix** | `0.2` | `2.455` tok (`33.75s`) | **`72.71 t/s`** | `72.8%` (`2.46`) | `33.78 ms` | **5/5 aghi & bug trovati** (`17`, `21750`, `30000`, shift UB, `attempt<0`) + **compilato & eseguito `g++ -std=c++20`: `CPP_TESTS_PASSED`** |
| **T2 — `ThreadSafeTTLLRUCache` O(1) Python da zero (no `OrderedDict`, `RLock`, 4 thread)** | `0.2` | `3.695` tok (`50.71s`) | **`72.85 t/s`** | `73.5%` (`2.47`) | `33.89 ms` | **Eseguito con `python3`: `ALL_TESTS_PASSED` (`rc=0`)** su eviction LRU, refresh `get`, fake-clock TTL, `capacity=1`, stress 4 thread |
| **T3 — Analisi Architetturale in Italiano su `fattn-gqa-vec.cuh` (MI50 `gfx906`)** | `0.6` | `3.000` tok (`49.50s`) | **`60.58 t/s`** | `52.3%` (`2.05`) | `33.77 ms` | **4/4 check tecnici PASS** (`wave64`, `60 CU`, `SPLIT_K=15`, `LOG2E/exp2`, `__ballot`/`__popcll`) |

- **Prompt Processing su 193.946 token reali**: `735.69 t/s` (`263.6 s`)
- **Telemetria MI50 sotto carico continuo**: VRAM `31.20 / 34.34 GB`, temperature `66°C` edge / `72°C` junction / `66°C` HBM2 — **zero throttling termico**.

### Come è Cambiato il Prefill (Prompt Processing)?
Il prefill è aumentato leggermente ma in modo reale:
- **A 125k (`--ctx-size 131072`)**: da **`760.79 t/s`** (`B0` baseline) a **`771.14 t/s`** (`+10.35 t/s`, `+1.4%`).
- **A 200k (`--ctx-size 204800`, 199.033 token)**: da **`~740.5 t/s`** (`C0/C3` baseline) a **`746.80 t/s`** (`E3`, `+6.2 t/s`, ~2.5s risparmiati su un prefill da zero a 200k).
- **Perché il guadagno è concentrato sul Decode e non sul Prefill**: durante il prefill massivo (`-b 2048 -ub 2048`) il collo di bottiglia della MI50 è quasi interamente **compute-bound** sulle grandi `MUL_MAT` (`rocBLAS` GEMM), che saturano già le ALU della `gfx906`. Le ottimizzazioni `D1`, `C1_v2`, `C2C3`, `D3` ed `E1–E3` abbattono invece il traffico HBM2 sparso e i lanci kernel per token di decode (`-6.17 ms/ciclo`, `+19%` puro in decode).

### Dettaglio dei Prompt Usati nella Prova del 9 (194k Reali)
Per evitare benchmark sintetici su testo ripetitivo, il corpus di sistema è stato costruito concatenando **27 file sorgenti C++/HIP reali** del repository (`fattn-gqa-vec.cuh`, `qwen4exp.cpp`, `fusion.cu`, `top-k.cu`, ecc.) per **`193.756` token unici**, con **3 aghi tecnici** inseriti a ~10% (~20k), ~50% (~100k) e ~90% (~180k) del contesto:
- **Ago 1 (~20k, `INTERNAL_SPEC_ALPHA`)**: definizione di `const int CONFIG_SHARD_FACTOR = 17;`.
- **Ago 2 (~100k, `INTERNAL_SPEC_BACKOFF`)**: funzione C++ `compute_retry_backoff(int attempt)` contenente 3 bug intenzionali (shift su `int` firmato per `attempt >= 31`, `attempt < 0` con shift negativo UB, cap errato `60000 ms` invece di `30000 ms`).
- **Ago 3 (~180k, `INTERNAL_SPEC_BETA`)**: formula vincolante `timeout_ms = CONFIG_SHARD_FACTOR * 1250 + 500` (che obbliga il modello a collegare dati distanti ~160k token).

Su questo contesto da 194k sono stati eseguiti **3 prompt utente reali** via `/v1/chat/completions`:
1. **T1 (Multi-Needle + C++20, `T=0.2`)**: estrarre `CONFIG_SHARD_FACTOR`, calcolare passo-passo `timeout_ms` (`21750`), elencare tutti e 3 i bug e riscrivere `compute_retry_backoff` in **C++20 compilabile con `g++ -std=c++20`** con `main()` e 4 `assert` -> *compilato ed eseguito realmente: `CPP_TESTS_PASSED`*.
2. **T2 (Algoritmo Python O(1), `T=0.2`)**: implementare da zero `ThreadSafeTTLLRUCache` in Python 3 (lista doppiamente concatenata manuale, **senza** `OrderedDict`, `threading.RLock`, `clock` iniettabile, TTL O(1)) con 5 `assert` (eviction LRU, refresh su `get`, TTL con fake clock, `capacity=1`, stress test concorrente a 4 thread) -> *eseguito realmente con `python3`: `ALL_TESTS_PASSED`*.
3. **T3 (Analisi Architetturale MI50 `gfx906`, `T=0.6, top_p=0.95`)**: spiegare dal vivo il codice reale di `fattn-gqa-vec.cuh` presente nel contesto (`k_direct_compact_512blocks_mi50`, barriere `j >= 64` vs `__builtin_amdgcn_wave_barrier()`, scelta di `SPLIT_K=15` e `G_SUB=4` sulle 60 CU della MI50, trucco `LOG2E` su `q_d[g]`) e proporre 2 ulteriori ottimizzazioni concrete.

---

## Cosa Abbiamo Fatto per Arrivarci (Architettura delle Ottimizzazioni)

Ogni singola ottimizzazione è **matematicamente equivalente (bit-exact / IEEE-754)** e compatibile con **HIP Graph**:

1. **Fase B (`B1–B5v2`) — Fondamenta MI50 `gfx906` (`43.49 → 60.47 t/s` @ 125k)**:
   - **`fattn-vec` sparse multi-query (`Q->ne[1] <= 4`)**: abilita la FlashAttention vettoriale sparsa anche nel verify MTP (`ne1=3`).
   - **`B4`**: kernel dedicato per `gather_pooled`, parallelizzazione del `lightning-indexer` su `N_Q` e `top-k` single-block veloce.
   - **`B3v2`**: fusione vettorizzata `2*sigmoid` su `mHC` (`DSV4_HC_POST`) e `gated_rms_norm` strided per GDN.
   - **`B5v2`**: tuning `MMVQ` wave64 per `small_k` (`nwarps=1`, eliminazione secondo warp inattivo e barriere LDS) + `draft-mtp` con graph lock & persistenza HIP Graph.

2. **`D1` — Multi-CU Radix Top-K HIP-Graph-Safe (`top-k.cu`, `+4.00 t/s` @ 200k)**:
   - Sostituisce il singolo blocco su 1 CU per i vettori QSA lunghi (`ncols >= 4096 && k >= 64`, lasciando invariato il router MoE `256 -> 8`) con una pipeline 4-kernel su tutte le **60 CU** (istogramma 11-bit + filtro + refine 21-bit + tie-breaker deterministico 6-bit su indice di colonna minore) usando buffer `static __device__` BSS (zero `cudaMalloc`/`cudaMemset`).
   - Riduce `TOP_K` sui 10 layer QSA da **`3.14 ms → 0.80 ms`**.

3. **`C2C3` — Direct Top-K Compact + GQA-4 Sparse `Q8_0` FlashAttention (`fattn-gqa-vec.cuh`, `fattn-vec.cuh`, `fattn.cuh`, `fusion.cu`, `ggml-cuda.cu`)**:
   - **Eliminazione roundtrip maschera F16 (`28.7 MB/step`)**: svolge il wrapper `GGML_OP_RESHAPE`, salta `FILL(keep=0)` e `TOP_K_MASK` quando l'unico consumer è `FLASH_ATTN_EXT`, mantiene vivi `top_k`/`score`/`blocks`/`extra` in `ggml_gallocr` (`add_alloc_dep`) e compatta direttamente i `<= 512` blocchi in LDS con bitonic sort **wave64 lockstep** (`45 → 15` barriere `__syncthreads()`).
   - **Kernel GQA-4 Sparse `Q8_0/Q8_0` (`D=256, SPLIT_K=15`)**: elabora 4 teste Q per blocco leggendo ogni riga `K`/`V` una sola volta per 4 teste con `__builtin_amdgcn_sdot4` e `exp2f` hardware (`v_exp_f32`, con `LOG2E` assorbito su `q_d[g]` dopo la quantizzazione `Q8_1`). `SPLIT_K=15` genera `60/120/180/240` blocchi per `n_queries=1..4` (multiplo esatto delle 60 CU della MI50).
   - Riduce `FLASH_ATTN_EXT` + `TOP_K_MASK` da **`~2.93 ms → 1.22 ms`**.

4. **`C1_v2` — Zero-Copy `Q8_0` Indirect Lightning Indexer (`lightning-indexer.cu`, `fusion.cu`)**:
   - Fonde `GET_ROWS(Q8_0) → RESHAPE → FILL(weights) → LIGHTNING_INDEXER` eliminando le 10 `GET_ROWS` da 50k blocchi per step (`0 / 268.800` diff verificato live su GPU, `-0.53 ms/ciclo`).

5. **`D3` — Batched MMVQ `gfx906` (`mmvq.cu`)**:
   - Estende `small_k` (`nwarps=1`) e `halve_iters` (`nwarps=4` su `Q8_0` small-N large-K) da `ncols_dst == 1` a `ncols_dst = 2..4` per accelerare il percorso `verify` MTP (`ne1=3`).

6. **`E1 + E2 + E3` — Qwen4 Mega-Fusion Bit-Exact (`fusion.cu`, `fattn-gqa-vec.cuh`)**:
   - Elimina **~400 lanci di micro-kernel FP32/step** preservando esattamente l'aritmetica IEEE-754 (`__fadd_rn`, `__fmul_rn`, `ggml_cuda_op_silu_single`, `log1pf(expf(x))`):
     - `80×` mHC `SCALE → VIEW → SILU` (dual output)
     - `40×` MoE shared expert `SIGMOID → MUL → ADD` (in-place safe su `moe_out`/`shexp`)
     - `30×` GDN strided `ADD → SOFTPLUS → MUL` (supporto `VIEW` non contiguo su `alpha`)
     - `40×` strided `SIGMOID(VIEW) → MUL` (30× GDN + 10× QSA)
     - `1×` PLE gate 7-op (`SCALE → SGN → ABS → CLAMP → SQRT → MUL → SIGMOID`)
     - `39×` residual 3-way `ADD(ADD(a, b), c)` vettorizzato `float4`.

> **Nota architetturale (`D0` archiviata)**: una patch sperimentale `D0` (KV-only catch-up) è stata testata e definitivamente scartata perché l'overhead di sincronizzazione/PCIe rallentava l'esecuzione rispetto al guadagno teorico.

---

## Applicabilità ad Altri Modelli (MoE & Densi su MI50 `gfx906`)

- **Valide per TUTTI i modelli (Densi & MoE su MI50 `gfx906`)**:
  - `MMVQ` wave64 `small_k` + `halve_iters` (`B5v2` + `D3`, sia `ncols=1` sia `ncols=2..4` per speculative decoding)
  - HIP Graph lock / persist / multi-batch / fast graph update
  - `fattn-gqa-vec` (`Q4_0` dense) + `fattn-vec` sparse & fusioni generiche (`ADD3`, strided `SIGMOID → MUL`, `RMS_NORM → MUL → SIGMOID → MUL`)
- **Valide per altri MoE con Shared Expert / Gated DeltaNet (es. Qwen3-Next / Qwen3.5 / DeepSeek-like)**:
  - Fusione `MoE shared expert SIGMOID → MUL → ADD` (`40×`)
  - Fusioni Gated DeltaNet (`ADD → SOFTPLUS → MUL` strided, `gated_rms_norm`)
- **Specifiche per Qwen4 / architetture con QSA + Lightning Indexer + mHC**:
  - `D1` (Radix Top-K 60 CU su pool `>= 4096`), `C1_v2` (Q8 Indirect Lightning Indexer), `C2C3` (Direct Top-K Compact + GQA-4 Sparse `Q8_0` FA `D=256`), `E2/E3` mHC `SCALE → VIEW → SILU` e PLE 7-op.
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
