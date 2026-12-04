# JSON-отчёты бенчмарков

В `results/` сохраняются JSON-отчёты отдельных запусков бенчмарка. После успешного запуска CLI выводит один JSON-объект в stdout, а `>` сохраняет его в указанный файл. Прогресс выводится в stderr. `NaN` и бесконечности записываются как `null`. [Команды запуска](../README.md#validation-and-benchmarking)

| Пример файла | Аргументы CLI | Содержимое |
| --- | --- | --- |
| `gemm-t4.json` | `--mode gemm` | Синтетический GEMM со скалярным и групповым zero point и размер весов проекций |
| `dense-t4.json` | `--mode course --method dense` | FP16-модель и latency FP16-проекций |
| `rtn-t4.json` | `--mode course --method rtn` | Сравнение FP16 и симметричного RTN на GEMM и на всей модели |
| `rtn-asym-t4.json` | `--mode course --method rtn_asym` | Сравнение FP16 и асимметричного RTN на GEMM и на всей модели |
| `awq-t4.json` | `--mode course --method awq` | Сравнение FP16 и AWQ на GEMM и на всей модели |
| `summary.json` | `python -m benchmarks.summary ... --json results/summary.json` | Сводка нескольких отчётов |

## Поля JSON

На верхнем уровне отчёта записываются `mode`, `activation_dtype`, `group_size`, GPU и версии CUDA, PyTorch и Triton. У синтетического прогона `weight_source` равен `synthetic`. Отчёты режима `course` дополнительно содержат `method`, `quantized_projections`, ревизии модели и датасета и версию Transformers.

| Поле | Содержимое |
| --- | --- |
| `run` | `argv` без пути к скрипту, разобранные аргументы `args`, время начала и конца `started_utc`, `finished_utc` (ISO 8601, UTC) и `duration_s`. |
| `environment.git` | `commit`, `branch` и `dirty`: изменены ли отслеживаемые файлы. Неотслеживаемые файлы, например свежие отчёты, не считаются. `null`, если git недоступен. |
| `environment` | `python`, `platform`, версии `packages` (torch, triton, transformers, datasets, numpy, `null` для отсутствующих), `cuda`, `cudnn`, `gpu` (`name`, `capability`, `sm_count`, `total_memory_bytes`, `driver`) и `env` - значения `CUDA_VISIBLE_DEVICES`, `TRITON_*`, `PYTORCH_CUDA_ALLOC_CONF` и `CUBLAS_WORKSPACE_CONFIG`. Домашний каталог заменён на `~`. Имена пользователей, hostname и email не записываются. |
| `gpu_state[]` | Снимки `nvidia-smi` того GPU, на котором работает PyTorch: `label` (`start`, `... before` и `... after` вокруг каждого блока замеров, `end`), `utc`, `clocks.sm`, `clocks.mem`, `clocks.max.sm`, `clocks.max.mem` (MHz), `temperature.gpu` (°C), `power.draw`, `power.limit`, `enforced.power.limit` (W), `pstate`, `utilization.gpu` (%), `memory.used` (MiB) и маска причин замедления `clocks_event_reasons.active` (на старых драйверах `clocks_throttle_reasons.active`). Поле, которое `nvidia-smi` не отдаёт, равно `null`, причина записывается в `errors`. Без `nvidia-smi` снимок содержит только `error`. |
| `kernel_tuning` | `tuning_report()` в конце запуска: конфиги autotune GEMM по ключам (`M_BUCKET`, `N`, `K`, dtypes аргументов), конфиги тюнера GEMV по формам, результаты проб вариантов GEMM, fallback и счётчики быстрого запуска. |
| `quantization` | Только режим `course`: `method`, `label` и `group_size` (`null` у `dense`). У AWQ также `calibration` (`dataset`, `config`, `split`, `samples`, `tokens`, `seed`) и `layers` - журнал поиска AWQ по слоям. |
| `summary` | `gemm_geomean_speedup`: геометрическое среднее `speedup_vs_dense` по кейсам `course` (`M = 128, 512, 2048`), `small_m` (`M < 128`) и `all`, `null` без W4A16. В режиме `gemm` также `gemm_geomean_speedup_by_zero_point` с теми же классами для каждого формата zero point. |
| `gemm[]` | Четыре проекции с размерами и объёмом весов в байтах, в режиме `gemm` - для каждого формата zero point. `zero_point` равен `scalar` или `grouped`. Compression ratios считаются относительно FP16 отдельно для packed weights и W4A16 со scales и zero points. У `--method dense` из объёмов только `dense_weight_bytes`. |
| `gemm[].quantization_error` | Только режим `course` с квантизацией. Ошибка квантизации относительно исходных FP16-весов: `weight_relative_l2`, `output_relative_l2` и `output_max_abs` на реальных входах проекции, `tokens` - число токенов. [Определение](../benchmarks/README.md#gemm) |
| `gemm[].cases[]` | Замеры для каждого `M` из `--rows`. `regime` - `gemv` при `M = 1`, иначе `gemm`. `size_class` - `course`, `small_m` или `other`. Latency FP16 и W4A16 в µs по Triton `do_bench` (`p50_us`, `p90_us`), speedup по p50, max abs error и relative L2 error. `kernel_error` содержит ту же ошибку кернела (`max_abs`, `relative_l2`) и эталон в `reference`. `dense_host_us` и `w4a16_host_us` - wall clock на вызов при вызовах подряд, с host-оверхедом запуска. |
| `gemm[].cases[].repeats`, `.stats` | Значения каждого повтора (`dense_p50_us`, `dense_p90_us`, `dense_host_us`, те же для `w4a16` и `speedup_vs_dense`) и их `mean`, `std`, `min`, `max`, `cv`. Latency-ключи кейса - медиана по повторам. При одном повторе `std` и `cv` равны `null`. |
| `model.dense`, `model.w4a16` | Результаты FP16 и W4A16 для всей модели, только в режиме `course`. У `--method dense` только `model.dense`. |
| `model.*.generation` | TTFT, TPOT и end-to-end latency в ms (p50/p90). Prefill, decode и output throughput в tokens/s (медиана). `allocated_before_bytes` - память перед измеряемыми запросами, `peak_allocated_bytes` и `peak_reserved_bytes` - пики за них. Значения - медиана по раундам `--repeats`, пики - максимум. `repeats` и `stats` - по раундам. |
| `model.*.wikitext2_perplexity` | WikiText-2 perplexity (`ppl`), суммарный NLL (`sum_nll`) и число target tokens (`n_targets`). |
| `model.*.weight_bytes` | Размер уникальных tensor storages из `state_dict` в байтах. Общие веса учитываются один раз. |
| `model.*.weight_breakdown` | Тот же объём по составу: `packed_bytes`, `scales_bytes` и `zero_points_bytes` (буферы `W4Linear`), `bias_bytes`, `other_bytes` (эмбеддинги, нормализации и неквантованные веса) и `total_bytes`, равный `weight_bytes`. |
| `model.*.memory` | `resident_allocated_bytes` и `resident_reserved_bytes` перед замерами. `generation_peak_allocated_bytes` и `generation_peak_reserved_bytes`. `perplexity_allocated_before_bytes`, `perplexity_peak_allocated_bytes` и `perplexity_peak_reserved_bytes`. `generation_peak_minus_resident_bytes` и `perplexity_peak_minus_resident_bytes` - пик allocated за вычетом resident. [Протокол](../benchmarks/README.md#память) |

## Сводка

`python -m benchmarks.summary` печатает Markdown-таблицы, а с `--json` сохраняет те же числа. Файлы без `mode` и `gemm`, например прежняя сводка, пропускаются.

| Поле | Содержимое |
| --- | --- |
| `reports[]` | Файл, `mode`, `method`, версия кода (`commit` из 12 символов, `+dirty` при незакоммиченных изменениях) и `started_utc`. |
| `models` | По вариантам `dense`, `rtn`, `rtn_asym`, `awq`: `label`, `reports` и `metrics` - PPL, объёмы весов, память, latency и throughput генерации, geomean speedup GEMM. Dense FP16 собирается из `model.dense` всех отчётов `course`. |
| `gemm[]` | По группам `(mode, method)`: `versions`, geomean speedup по классам и `rows` - значения по `(projection, zero_point, m)`. |
| `ab[]` | Для отчётов `--mode gemm` соседних версий (по `started_utc`): `old`, `new`, `rows` с W4A16 p50 до и после, `ratio` = new / old и контроль `dense_ratio`, `geomean_ratio` по классам и `dense_geomean_ratio`. |
| `autotune_differences[]` | Ключи кернелов, для которых отчёты одной группы выбрали разные конфиги, и конфиг каждого отчёта. |

Каждая метрика в `models` и `gemm[].rows` агрегирована по запускам: `median`, `mean`, `std`, `min`, `max`, `cv`, `n`.
