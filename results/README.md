# Результаты бенчмарков на Tesla T4

[Итоги проекта](../README.md) · [Протокол измерений](../benchmarks/README.md) · [Запуск в Colab](../docs/colab.md)

[`gemm-t4.json`](gemm-t4.json) содержит замеры на синтетических весах. В [`rtn-t4.json`](rtn-t4.json) и [`awq-t4.json`](awq-t4.json) можно сравнить отдельные проекции и всю Llama-3.2-1B-Instruct до и после квантизации.

## Benchmark summary

[`benchmarks.summary`](../benchmarks/summary.py) собирает Markdown-таблицы из JSON. Запустите команду из корня репозитория с Python 3.11 или новее.

```bash
python3 -m benchmarks.summary results/gemm-t4.json results/rtn-t4.json results/awq-t4.json
```

`Model comparison` группирует результаты по методу. Столбец `Dense FP16` объединяет замеры `model.dense` из всех прогонов `course`. Для нескольких прогонов формат ячейки - медиана ± выборочное стандартное отклонение.

В каждой таблице `GEMM` по 12 строк - четыре проекции при `M = 128, 512, 2048`. Например, для `q_proj` при `M = 128` на синтетических весах медиана времени на GPU составила 87.92 мкс в FP16 и 73.68 мкс в W4A16. Отсюда `speedup_vs_dense = 87.92 / 73.68 ≈ 1.19×`.

## Размер весов и perplexity

После AWQ коды INT4 для `q_proj` занимают 2 MiB, масштабы (scales) - 64 KiB, смещения (zero points) - 32 KiB. Общий размер весов включает и слои, оставшиеся в FP16.

| Веса | FP16, MiB | AWQ, MiB | Сжатие |
| --- | ---: | ---: | ---: |
| `q_proj` без метаданных | 8 | 2 | 4.00× |
| `q_proj` + scales + zero points | 8 | 2.094 | 3.82× |
| Вся модель | 2357.1 | 986.9 | 2.39× |

На WikiText-2 test оценили 289 075 предсказаний следующего токена. Perplexity составила 11.489 для FP16, 14.877 для симметричного RTN и 12.987 для AWQ.

## Структура JSON

Команда `python -m benchmarks` записывает аргументы и время в `run`, коммит и версии пакетов в `environment`, а частоты, температуру и мощность GPU в `gpu_state`. Параметры квантизации и калибровки AWQ доступны в `quantization`, конфигурации ядер - в `kernel_tuning`.

### Проекции

Найдите запись в `gemm[]` по `projection` и `zero_point`, затем выберите в `cases[]` нужное число токенов `m`.

| Метрика | FP16 | W4A16 |
| --- | --- | --- |
| GPU p50, мкс | `dense_latency.p50_us` | `w4a16_latency.p50_us` |
| GPU p90, мкс | `dense_latency.p90_us` | `w4a16_latency.p90_us` |
| Host latency, мкс | `dense_host_us` | `w4a16_host_us` |

`kernel_error` относится к конкретному `m`, а `quantization_error` - ко всей проекции. Коэффициент сжатия без метаданных хранится в `packed_compression_vs_fp16`, с метаданными - в `w4a16_compression_vs_fp16`.

В `summary.gemm_geomean_speedup` приведено среднее геометрическое ускорений для размеров задания (`course`), `M < 128` (`small_m`) и всех размеров (`all`).

### Модель

Режим `course` записывает результаты FP16 в `model.dense`. При квантизации он также сохраняет результаты W4A16 в `model.w4a16`.

| Поле | Метрики |
| --- | --- |
| `generation` | TTFT, TPOT и E2E в мс (p50, p90), скорость в токенах/с |
| `wikitext2_perplexity` | Perplexity (`ppl`), сумма отрицательных логарифмов вероятностей (`sum_nll`), число предсказаний следующего токена (`n_targets`) |
| `weight_bytes`, `weight_breakdown` | Общий размер весов и разбивка по типам тензоров, байты |
| `memory` | Память до замера (`resident_*`), пики при генерации (`generation_peak_*`) и оценке PPL (`perplexity_peak_*`) |

## Сравнение прогонов

Отдельные замеры внутри прогона хранятся в `repeats`, их разброс - в `stats`. Чтобы сравнить несколько прогонов, передайте файлы в `benchmarks.summary` с флагом `--json results/summary.json`.

В `summary.json` поле `reports` перечисляет файлы и версии кода, `autotune_differences` показывает различия в конфигурациях ядер, а `ab` содержит результаты [A/B-тестов](../docs/profiling.md#сравнение-версий-ядра) на синтетических весах.
