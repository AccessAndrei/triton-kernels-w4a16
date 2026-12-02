# W4A16 Triton Kernels

W4A16-инференс Llama-3.2-1B на Triton с INT4 packed weights и FP16-активациями. `W4Linear` оборачивает общий Triton-кернел в слой PyTorch. Бенчмарки сравнивают FP16 baseline с RTN и AWQ на отдельных проекциях и на всей модели.

[Setup](#setup) · [Validation and Benchmarking](#validation-and-benchmarking) · [Quantization Pipeline](#quantization-pipeline) · [Source Tree](#source-tree)

**Status.** Доступны `W4Linear`, PyTorch reference, CLI бенчмарков, общий GEMM (fused GEMM для `M > 1` и split-K GEMV для `M = 1`), INT4 packing, RTN quantize+pack и AWQ. Кернелы и AWQ перенесены из ноутбука `awq_w4a16_llama1b_t4.ipynb`. RTN-кернел сделан из кернела квантизации ноутбука, но с симметричной сеткой.

## Setup

Окружение для запуска на GPU - Linux x86-64, NVIDIA T4 (`sm_75`) и Python 3.12 или 3.13. Зависимости фиксируют PyTorch 2.6.0 с CUDA 12.4 и Triton 3.2.0. Команды выполняются из корня репозитория. [Зависимости](requirements.txt)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m benchmarks --help
```

Формат packed weights можно проверить на CPU с установленным PyTorch. В слове `0x76543210` коды идут от `0` до `7`, начиная с младших четырёх бит.

```python
import torch

from w4a16.reference import dequantize_weight

packed = torch.tensor([[0x76543210]], dtype=torch.int32)
scales = torch.tensor([[0.5]], dtype=torch.float16)
weight = dequantize_weight(packed, scales, zeros=8, group_size=8)
print(weight.tolist())  # [[-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5]]
```

## Validation and Benchmarking

### Kernel Tests

Для GEMM, INT4 packing и RTN quantize+pack предусмотрены отдельные CUDA-тесты. В тесте GEMM packed weights формируются независимо от `pack_codes`. Результат `linear_w4a16` сравнивается с PyTorch reference для скалярного и группового zero point, включая случаи с `M=1` и неполными тайлами.

```bash
# GEMM
python -m unittest -v \
  tests.test_kernels.KernelTests.test_gemm_matches_same_codes_with_grouped_zeros_and_partial_tiles

# INT4 packing
python -m unittest -v tests.test_kernels.KernelTests.test_packing_order_and_signed_words

# RTN quantize+pack
python -m unittest -v tests.test_rtn.RTNTests.test_quantize_and_pack_matches_rtn_grid

# AWQ: упакованные коды против весов из поиска и калибровка маленькой Llama
python -m unittest -v tests.test_awq
```

Для запуска полного набора через `python -m tests` требуются все три компонента. Набор включает проверку инференса небольшой модели Llama с проекциями `W4Linear`.

### Synthetic GEMM

Для режима `gemm` требуется реализация `linear_w4a16`. Бенчмарк генерирует packed weights для четырёх типовых размеров проекций Llama. Для каждого размера отчёт содержит latency и ошибку при `M = 128, 512, 2048`, а также размер весов в байтах. Для FP16 baseline и проверки ошибки используется `F.linear` на весах, деквантизованных из тех же INT4-буферов.

```bash
mkdir -p results
python -m benchmarks --mode gemm > results/gemm-t4.json
```

### End-to-End Llama Evaluation

Для полного прогона требуются GEMM и реализация выбранного метода квантизации. Бенчмарк загружает Llama-3.2-1B-Instruct и WikiText-2. В отчёт входят latency проекций, размер весов в байтах, throughput генерации с KV-cache и perplexity. Latency FP16 baseline измеряется на исходных весах. Ошибка W4A16 рассчитывается относительно `F.linear` на деквантизованных весах из тех же INT4-буферов.

```bash
mkdir -p results
python -m benchmarks --mode course --method rtn > results/rtn-t4.json
python -m benchmarks --mode course --method awq > results/awq-t4.json
```

AWQ получает калибровочные токены из WikiText-2 train. CLI пишет прогресс в stderr и по завершении выводит JSON в stdout. [Поля JSON-отчёта](results/README.md)

## Quantization Pipeline

1. **Общий GEMM.** Требуется реализация `linear_w4a16(x2d, packed, scales, zeros, group_size)`. `W4Linear` вызывает этот launcher по умолчанию в бенчмарках и в модели. GEMM-тест проверяет его на заранее подготовленных packed weights. [GEMM](w4a16/kernels/gemm.py) · [Тест](tests/test_kernels.py)
2. **RTN.** Требуется реализация `quantize_pack_symmetric(weight, group_size)`. Функция принимает FP16-веса `[N, K]` и возвращает `(packed, scales, 8)`, где `8` - скалярный zero point. `quantize_model` уже вызывает её для нужных проекций Llama и заменяет их на `W4Linear` с сохранением bias. [RTN](w4a16/methods/rtn/quantize.py) · [Тесты RTN](tests/test_rtn.py)
3. **AWQ.** Требуются `quantize_model(model, *, group_size, calibration_ids)` и `pack_codes(codes)`. `quantize_model` получает `calibration_ids` как CPU-тензор `torch.long[samples, tokens]`. Подготовка весов включает калибровку, получение INT4-кодов и параметров деквантизации и замену проекций на `W4Linear`. `pack_codes` переводит готовые коды `uint8[N, K]` со значениями `0..15` в общий формат `int32[K/8, N]`. `llama_projection_paths(model)` возвращает пути к четырём attention- и трём MLP-проекциям каждого блока. Реализация повторяет AutoAWQ: поиск масштабов по сетке из 20 точек, поиск клиппинга, асимметричные коды с zero points `uint8 [K/G, N]`. Гиперпараметры собраны в `AWQConfig`. [AWQ](w4a16/methods/awq/quantize.py) · [Packer](w4a16/kernels/quantize_pack.py) · [Проекции Llama](w4a16/llama.py)

### Shared GEMM Interface

Для матрицы весов `[N, K]` размеры `K` и `N` соответствуют `in_features` и `out_features`. `M` - число строк активаций. Группы размером `G = group_size` формируются вдоль `K`. Размер `K` должен делиться на `8` и на `G`. Все входные тензоры должны быть contiguous и находиться на одном CUDA-устройстве.

| Аргумент | Shape и dtype |
| --- | --- |
| `x2d` | FP16 `[M, K]`. Требуется поддержка `M=1` для decode и неполных тайлов. |
| `packed` | `int32[K/8, N]`. В каждом слове восемь соседних кодов вдоль `K`, первый в младших четырёх битах. |
| `scales` | FP16 `[K/G, N]`. |
| `zeros` | Python `int` (`8` для RTN) или целочисленный тензор `[K/G, N]`. |

Для элемента веса `W[n, k]` используется scale `scales[k // G, n]`. Групповой zero point берётся из `zeros[k // G, n]`. В обоих режимах CLI `G = 128`.

Кернел распаковывает коды внутри GEMM. Zero point вычитается в более широком dtype. Вес деквантизуется по формуле `fp16(fp16(code - zero) * scale)`. GEMM с транспонированной матрицей весов использует FP32 accumulation. Launcher возвращает FP16 `[M, N]`. `W4Linear` приводит вход `[..., K]` к contiguous `[M, K]`, прибавляет bias при его наличии и возвращает результат с shape `[..., N]`. [PyTorch reference](w4a16/reference.py) · [Слой](w4a16/linear.py)

## Source Tree

```text
.
├── w4a16/
│   ├── kernels/
│   │   ├── gemm.py                  # Контракт и launcher общего W4A16 GEMM
│   │   └── quantize_pack.py         # Интерфейс INT4 packing
│   ├── methods/
│   │   ├── __init__.py              # quantize_model и выбор метода подготовки весов
│   │   ├── rtn/quantize.py          # Симметричный quantize+pack и замена проекций
│   │   └── awq/quantize.py          # Точка входа калибровки и подготовки весов AWQ
│   ├── llama.py                     # Пути к проекциям attention и MLP в блоках Llama
│   ├── linear.py                    # W4Linear, packed weights и вызов launcher
│   └── reference.py                 # PyTorch reference для unpack и dequantize
├── benchmarks/
│   ├── __main__.py                  # CLI и JSON-отчёт. Speedup по p50, compression ratios к FP16
│   │                                # для INT4-кодов и W4A16 с метаданными. Число квантованных проекций.
│   │                                # Размер весов проекций и модели в байтах, включая scales и zero points
│   ├── gemm.py                      # FP16/W4A16 latency (p50/p90, µs)
│   │                                # Max abs error и relative L2 error относительно F.linear
│   ├── model.py                     # TTFT, TPOT и end-to-end latency (p50/p90, ms)
│   │                                # Prefill, decode и output throughput (медиана, tokens/s)
│   │                                # Perplexity, суммарный NLL и число target tokens
│   └── timing.py                    # CUDA latency (p50/p90, µs) через Triton do_bench
├── tests/
│   ├── __main__.py                  # Запуск unittest discovery с проверкой CUDA
│   ├── test_kernels.py              # INT4 packing, GEMM, PyTorch reference и W4Linear
│   ├── test_rtn.py                  # RTN quantize+pack и инференс маленькой Llama
│   ├── test_awq.py                  # Упаковка AWQ-кодов и калибровка маленькой Llama
│   └── test_benchmarks.py           # CLI, latency, размер весов, генерация и perplexity
├── pyproject.toml                    # Метаданные Python-пакета
└── requirements.txt                 # Зависимости для запуска на T4
```
