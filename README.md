# W4A16 Triton Kernels — INT4-квантование и инференс Llama-3.2-1B


## 1. Цель и основные результаты

Цель проекта — реализовать групповое 4-битное квантование весов LLM и собственные Triton-кернелы для инференса с FP16-активациями на NVIDIA Tesla T4. Исследуем отдельно качество квантования, производительность матричного умножения и эффективность полной модели.

Реализованы симметричный RTN, асимметричный RTN и AWQ (Activation-aware Weight Quantization), общий формат хранения INT4-весов, fused GEMM для нескольких токенов и специализированный GEMV для одного токена.

Эксперименты проведены на NVIDIA Tesla T4 с моделью Llama-3.2-1B-Instruct. Основные результаты — сжатие весов модели в 2.39× (AWQ), снижение ошибки квантования относительно RTN по perplexity и ускорение отдельных проекций до 2.69×. Ускорения полной модели не получено.

## 2. Реализация

Реализованы симметричный RTN, асимметричный RTN и AWQ с размером группы 128 весов. Для AWQ собираем статистику активаций на WikiText-2 train (128 последовательностей по 512 токенов), подбираем масштабы входных каналов методом Duo Scaling и границы clipping по MSE выхода. Обратные масштабы встраиваются в соседние слои. Затем выполняем INT4-квантование и упаковку восьми весов в один INT32; scale хранится в FP16, zero point — в UINT8 (для симметричного RTN используется общий zero point = 8). В Llama заменяем 112 линейных проекций на `W4Linear`.

Для инференса реализованы fused GEMM (`M > 1`, `tl.dot`, Tensor Cores) и специализированный GEMV (`M = 1`, поэлементное умножение и редукция). Распаковка и деквантизация выполняются внутри кернела без сохранения полной FP16-матрицы в видеопамяти; накопление — FP32, выход — FP16. Используем tiling, grouped program ordering, компактную загрузку упакованных весов, bitcast INT4 → FP16, Split-K с редукцией внутри кернела, autotuning и Fast Launch для GEMV.

## 3. Результаты отдельных кернелов

### 3.1. Бенчмарк на реальных весах

Ускорение W4A16 относительно исходного FP16 по CUDA p50. Ниже — полная сетка для AWQ; для RTN и RTN asym приведены размеры задания и M=1.

| M | `q_proj` (2048×2048) | `k_proj` (512×2048) | `gate_proj` (8192×2048) | `down_proj` (2048×8192) |
| --- | --- | --- | --- | --- |
| 1 | 1.90× | 0.79× | 2.48× | 2.48× |
| 2 | 2.00× | 1.51× | 1.93× | 1.59× |
| 4 | 1.95× | 1.53× | 1.75× | 1.60× |
| 8 | 1.87× | 1.51× | 1.75× | 1.48× |
| 16 | 1.69× | 1.41× | 1.88× | 1.36× |
| 32 | 1.54× | 1.17× | 1.43× | 1.38× |
| 64 | 1.02× | 0.87× | 1.16× | 0.98× |
| 128 | 0.81× | 0.72× | 0.80× | 0.50× |
| 512 | 0.56× | 0.94× | 0.66× | 0.67× |
| 2048 | 0.66× | 0.56× | 0.83× | 0.88× |

**RTN**

| M | `q_proj` | `k_proj` | `gate_proj` | `down_proj` |
| --- | --- | --- | --- | --- |
| 1 | 1.83× | 0.56× | 2.69× | 2.39× |
| 128 | 0.83× | 0.74× | 0.78× | 0.48× |
| 512 | 0.57× | 0.90× | 0.64× | 0.70× |
| 2048 | 0.67× | 0.53× | 0.79× | 0.91× |

**RTN asym**

| M | `q_proj` | `k_proj` | `gate_proj` | `down_proj` |
| --- | --- | --- | --- | --- |
| 1 | 1.71× | 0.80× | 2.55× | 2.56× |
| 128 | 0.77× | 0.73× | 0.84× | 0.56× |
| 512 | 0.58× | 0.92× | 0.67× | 0.71× |
| 2048 | 0.63× | 0.56× | 0.84× | 0.89× |

| Метод | M=1–64 | M=128/512/2048 | Все M | Макс. relative L2 кернела |
| --- | --- | --- | --- | --- |
| RTN | 1.52× | 0.70× | 1.20× | 4.06e-04 |
| RTN asym | 1.52× | 0.71× | 1.21× | 4.05e-04 |
| AWQ | 1.52× | 0.70× | 1.20× | 4.07e-04 |

Для AWQ на M=1 выигрыш заметен на больших MLP-проекциях, но на небольшой `k_proj` его нет. При M=128/512/2048 все 12 AWQ-кейсов медленнее FP16.

### 3.2. Абсолютная latency AWQ (CUDA, мкс)

В каждой ячейке — FP16 → W4A16 (p50).

| M | `q_proj` | `k_proj` | `gate_proj` | `down_proj` |
| --- | --- | --- | --- | --- |
| 1 | 43.0 → 22.6 | 16.3 → 20.5 | 143.5 → 57.9 | 149.2 → 60.1 |
| 2 | 57.3 → 28.7 | 18.6 → 12.3 | 161.8 → 84.0 | 157.2 → 98.9 |
| 16 | 57.9 → 34.2 | 19.5 → 13.8 | 184.4 → 98.3 | 168.0 → 123.1 |
| 64 | 63.5 → 62.2 | 21.3 → 24.5 | 188.0 → 162.2 | 198.4 → 202.8 |
| 128 | 69.6 → 86.0 | 30.1 → 41.6 | 194.4 → 241.7 | 206.0 → 410.1 |
| 512 | 123.0 → 219.0 | 65.5 → 69.9 | 612.1 → 921.4 | 654.7 → 972.5 |
| 2048 | 639.1 → 962.9 | 124.7 → 223.3 | 2848.7 → 3430.4 | 3385.3 → 3851.8 |

**Host latency при M=1, AWQ (мкс)** — среда eager, отдельное измерение:

| Проекция | FP16 host | AWQ host | FP16 CUDA p50 | AWQ CUDA p50 |
| --- | --- | --- | --- | --- |
| q_proj | 39.69 | 53.37 | 43.01 | 22.62 |
| k_proj | 19.35 | 52.84 | 16.27 | 20.48 |
| gate_proj | 146.18 | 51.13 | 143.46 | 57.86 |
| down_proj | 136.07 | 99.73 | 149.25 | 60.10 |

На больших M выигрыша по GPU latency нет. Host latency также учитывает накладные расходы запуска, поэтому ускорение кернелов не обязательно приводит к ускорению всей модели.

## 4. Результаты полной модели

Llama-3.2-1B-Instruct, Tesla T4, CUDA 12.4, PyTorch 2.6.0, Triton 3.2.0. PPL измерена на WikiText-2 test.

| Метрика | FP16 | RTN | RTN asym | AWQ |
| --- | ---: | ---: | ---: | ---: |
| Perplexity ↓ | 11.489 | 14.877 | 14.367 | **12.987** |
| Рост PPL к FP16 | — | +29.5% | +25.1% | **+13.0%** |
| Веса, MiB ↓ | 2357.1 | 979.6 | 986.9 | 986.9 |
| Сжатие весов | 1.00× | 2.41× | 2.39× | 2.39× |
| Resident allocated, MiB ↓ | 2360.3 | 991.0 | 998.3 | 998.3 |
| Peak generation allocated, MiB ↓ | 2383.7 | 1006.3 | 1013.5 | 1013.5 |
| TTFT p50, мс ↓ | 25.59 | 42.74 | 43.03 | 41.45 |
| TPOT p50, мс ↓ | 20.10 | 26.20 | 25.80 | 26.34 |
| E2E p50, мс ↓ | 2577.35 | 3381.46 | 3321.33 | 3386.35 |
| Prefill, tok/s ↑ | 5001.16 | 2994.60 | 2974.83 | 3088.03 |
| Decode, tok/s ↑ | 49.76 | 38.17 | 38.75 | 37.97 |

Для скорости FP16 приведена медиана baseline трёх основных прогонов. AWQ снижает PPL на 12.7% относительно RTN и на 9.6% относительно RTN asym, а также уменьшает пиковую выделенную память при генерации на 57.5% относительно FP16. При этом end-to-end инференс остаётся медленнее FP16.

## 5. Выводы

- Реализован полный W4A16-пайплайн с собственными Triton-кернелами; максимальная relative L2 error кернелов на реальных весах — 4.07e-04.
- AWQ лучше остальных INT4-методов сохраняет качество модели, обеспечивая сжатие её весов в 2.39×.
- На малых M отдельные проекции ускоряются до 2.69×, но на больших M и при генерации полной модели ускорения не получено.
- Основные прогоны выполнены с одним повтором на метод; вклад отдельных оптимизаций не измерялся. Дополнительный RTN-прогон не объединён с основным из-за различий в структуре отчётов и отсутствия данных о конфигурации.

## 6. Запуск

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m benchmarks --help
```

```bash
python -m unittest -v tests.test_kernels
python -m unittest -v tests.test_rtn
python -m unittest -v tests.test_awq
# Полный набор
python -m tests
```

```bash
mkdir -p results
python -m benchmarks --mode gemm --repeats 3 > results/gemm-t4.json
python -m benchmarks --mode course --method rtn > results/rtn-t4.json
python -m benchmarks --mode course --method rtn_asym > results/rtn-asym-t4.json
python -m benchmarks --mode course --method awq > results/awq-t4.json

python -m benchmarks.summary results/gemm-t4.json results/rtn-t4.json results/rtn-asym-t4.json results/awq-t4.json
```

## 7. Source tree

```text
triton-kernels-w4a16/
├── w4a16/                     # Weight quantization and inference
│   ├── kernels/               # Triton kernels and launchers
│   │   ├── __init__.py        # Weight shape and group size checks
│   │   ├── gemm.py            # Fused W4A16 GEMM, single-token GEMV and autotuning
│   │   └── quantize_pack.py   # Pack eight INT4 codes into each INT32 word
│   ├── methods/               # Quantization methods
│   │   ├── __init__.py        # Select the quantizer and prepare the model
│   │   ├── rtn/quantize.py    # Symmetric and asymmetric round-to-nearest (RTN)
│   │   └── awq/quantize.py    # AWQ calibration, channel scaling and clipping
│   ├── linear.py              # W4Linear, the PyTorch layer for packed weights
│   ├── llama.py               # Select the seven projections in each Llama block
│   └── reference.py           # PyTorch reference for packing and dequantization
├── benchmarks/                # Performance and accuracy measurements
│   ├── __init__.py            # Shared CLI argument validation
│   ├── __main__.py            # Entry point for synthetic and full-model benchmarks
│   ├── gemm.py                # Time projections and compare outputs with F.linear
│   ├── model.py               # Llama generation speed and WikiText-2 perplexity
│   ├── timing.py              # GPU and host latency measurements
│   ├── environment.py         # Record software versions and GPU telemetry
│   ├── profile.py             # Profile a projection or token-by-token decoding
│   ├── summary.py             # Aggregate JSON reports into Markdown tables
│   └── README.md
├── tests/                     # Correctness and integration tests
│   ├── __init__.py            # Shared quantization group size for tests
│   ├── __main__.py            # Run the full test suite on CUDA
│   ├── test_kernels.py        # INT4 layout, GEMM, GEMV and W4Linear
│   ├── test_rtn.py            # RTN rounding and Llama layer replacement
│   ├── test_awq.py            # AWQ calibration, scaling and weight packing
│   └── test_benchmarks.py     # CLI arguments, metrics and report generation
├── docs/                      # Setup and profiling guides
│   ├── colab.md               # Run the project on a Tesla T4 in Google Colab
│   └── profiling.md           # PyTorch Profiler, Nsight Compute and Nsight Systems
├── results/                   # Benchmark reports from Tesla T4 runs
│   ├── gemm-t4.json
│   ├── rtn-t4.json
│   ├── awq-t4.json
│   └── README.md
├── pyproject.toml             # Python package metadata and build settings
├── requirements.txt           # Pinned dependencies for the T4 environment
└── README.md
```
