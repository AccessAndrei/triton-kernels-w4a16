# JSON-отчёты бенчмарков

В `results/` сохраняются JSON-отчёты отдельных запусков бенчмарка. После успешного запуска CLI выводит один JSON-объект в stdout, а `>` сохраняет его в указанный файл. Прогресс выводится в stderr. [Команды запуска](../README.md#validation-and-benchmarking)

| Пример файла | Аргументы CLI | Содержимое |
| --- | --- | --- |
| `gemm-t4.json` | `--mode gemm` | Синтетический GEMM и размер весов проекций |
| `rtn-t4.json` | `--mode course --method rtn` | Сравнение FP16 и RTN на GEMM и на всей модели |
| `awq-t4.json` | `--mode course --method awq` | Сравнение FP16 и AWQ на GEMM и на всей модели |

## Поля JSON

На верхнем уровне отчёта записываются `mode`, `activation_dtype`, `group_size`, GPU и версии CUDA, PyTorch и Triton. У синтетического прогона `weight_source` равен `synthetic`. Отчёты RTN/AWQ дополнительно содержат `method`, `quantized_projections`, ревизии модели и датасета и версию Transformers.

| Поле | Содержимое |
| --- | --- |
| `gemm[]` | Четыре проекции с размерами и объёмом весов в байтах. Compression ratios считаются относительно FP16 отдельно для packed weights и W4A16 со scales и zero points. |
| `gemm[].cases[]` | Замеры для `M = 128, 512, 2048`. Latency FP16 и W4A16 в µs (`p50_us`, `p90_us`), speedup по p50, max abs error и relative L2 error. |
| `model.dense`, `model.w4a16` | Результаты FP16 и W4A16 для всей модели, только в отчётах RTN/AWQ. |
| `model.*.generation` | TTFT, TPOT и end-to-end latency в ms (p50/p90). Prefill, decode и output throughput в tokens/s (медиана). |
| `model.*.wikitext2_perplexity` | WikiText-2 perplexity (`ppl`), суммарный NLL (`sum_nll`) и число target tokens (`n_targets`). |
| `model.*.weight_bytes` | Размер уникальных tensor storages из `state_dict` в байтах. Общие веса учитываются один раз. |
