# Бенчмарки W4A16

CLI `python -m benchmarks` сравнивает FP16 `F.linear` и W4A16 на CUDA. Команды запуска и требования к кернелам описаны в корневом README. [Запуск бенчмарков](../README.md#validation-and-benchmarking)

| Режим | Что измеряется | FP16 baseline для GEMM |
| --- | --- | --- |
| `--mode gemm` | GEMM на синтетических packed weights | Деквантизованные веса из тех же INT4-буферов |
| `--mode course` с `--method rtn` или `--method awq` | GEMM проекций первого блока и инференс Llama-3.2-1B-Instruct | Исходные FP16-веса модели |

## GEMM

Оба режима измеряют `q_proj`, `k_proj`, `gate_proj` и `down_proj` при `M = 128, 512, 2048`. Замеры через Triton `do_bench` возвращают latency p50/p90 в µs. Speedup рассчитывается как `p50 FP16 / p50 W4A16`.

Для проверки GEMM используются max abs error и relative L2 error относительно `F.linear` на весах, деквантизованных из тех же INT4-буферов. Подготовка весов и расчёт ошибок происходят вне замера latency. [Код GEMM-бенчмарка](gemm.py)

## Инференс модели

FP16 и W4A16 получают одинаковый prompt из 128 токенов WikiText-2 test и генерируют по 128 токенов. После 5 warmup-запросов измеряются 20 запросов со свежим KV-cache. TTFT показывает время до первого токена, TPOT - среднее время на токен после первого. Также измеряются end-to-end latency и prefill/decode/output throughput.

Perplexity считается на WikiText-2 test. Для AWQ калибровочные токены берутся из WikiText-2 train. [Код замеров модели](model.py) · [Формат JSON](../results/README.md)
