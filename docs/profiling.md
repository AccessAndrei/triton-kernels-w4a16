# Профилирование W4A16 на Tesla T4

[`benchmarks.profile`](../benchmarks/profile.py) измеряет отдельную проекцию или генерацию по одному токену (decode). Запускайте ячейки из корня репозитория после [установки в Colab](colab.md). Прогрев, подбор конфигурации и замеры времени проходят до записи профиля.

## PyTorch Profiler для `q_proj`

Сравним W4A16 и FP16 на `q_proj` (`K = N = 2048`) для одного токена (GEMV) и 128 токенов (GEMM). В каждой паре совпадают входы и синтетические INT4-веса. Для `dense` скрипт заранее восстанавливает веса в FP16.

```bash
%%bash
set -e
mkdir -p results/profile
for kernel in gemv dense; do
  .venv/bin/python -m benchmarks.profile --kernel "$kernel" --m 1 \
    --n 2048 --k 2048 --torch-profiler > "results/profile/$kernel-1.json"
done
for kernel in gemm dense; do
  .venv/bin/python -m benchmarks.profile --kernel "$kernel" --m 128 \
    --n 2048 --k 2048 --torch-profiler > "results/profile/$kernel-128.json"
done
```

По умолчанию в профиль попадают 100 вызовов (`--iters`) с общим смещением `zero point = 8`. Для групповых смещений добавьте `--zero-point grouped` в обе команды.

В `path` и `selected_config` указаны ядро и его параметры. В `compiled[]` - сетка запуска, число регистров, spills, shared memory и расчётная occupancy.

| Метрика | Поле JSON |
| --- | --- |
| GPU latency, мкс | `latency.p50_us`, `latency.p90_us` |
| Host latency, мкс | `host_us_per_call` |
| Запуски CUDA-ядер на вызов | `torch_profiler.kernel_launches_per_iter` |
| Суммарное время ядер на вызов, мкс | `torch_profiler.gpu_kernel_us_per_iter` |
| Расчётный трафик, байты | `ideal_dram_bytes.read`, `ideal_dram_bytes.write` |
| Эффективная пропускная способность, ГБ/с | `effective_gbps` |

Для `effective_gbps` считаем, что ядро один раз читает входы и один раз записывает выход. Делим этот объём на [GPU p50](../benchmarks/README.md#время-и-ускорение).

## Трафик памяти в Nsight Compute

Проверьте установку [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightComputeCli/) командой `!ncu --version`. В [GEMM](../w4a16/kernels/gemm.py) при `--packed-load 0` ядро вычисляет адрес для каждого веса, при `--packed-load 1` загружает одно слово `int32` на восемь весов.

```bash
%%bash
set -e
mkdir -p results/profile
for packed in 0 1; do
  out="results/profile/q-proj-$packed"
  ncu --profile-from-start off --metrics dram__bytes_read.sum --cache-control all \
    --clock-control none -o "$out" --log-file "$out.log" \
    .venv/bin/python -m benchmarks.profile --kernel gemm --m 128 --n 2048 --k 2048 \
    --packed-load "$packed" --iters 1 > "$out.json"
  ncu --import "$out.ncu-rep" --page raw --print-units base
done
```

Проверьте, что в `selected_config` различается только `PACKED_LOAD`. Сравните фактический объём чтения (`dram__bytes_read.sum`) с расчётным (`ideal_dram_bytes.read`). Время сравнивайте по отдельным запускам без профилировщика.

## Генерация в Nsight Systems

Проверьте `!nsys --version`. В этом примере сравниваем 32 шага decode в FP16 и RTN. Перед записью скрипт обрабатывает 128 токенов WikiText-2 test и выполняет три шага прогрева. В [Nsight Systems](https://docs.nvidia.com/nsight-systems/AnalysisGuide/) диапазон `w4a16-profile` охватывает весь замер, `w4a16-decode-step` - один шаг.

```bash
%%bash
set -e
mkdir -p results/profile
for method in dense rtn; do
  out="results/profile/decode-$method"
  nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
    --sample=none --cpuctxsw=none --show-output=false -o "$out" \
    .venv/bin/python -m benchmarks.profile --decode-tokens 32 --method "$method"
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum "$out.nsys-rep"
done
```

В `cuda_gpu_kern_sum` разделите суммы по столбцам `Instances` и `Total Time` на 32. Получите число запусков и время работы ядер на токен. На временной шкале видны паузы между запусками. Отчёт `cuda_api_sum` показывает время вызовов CUDA на CPU, `nvtx_sum` - длительность размеченных участков.

Для тех же шагов в PyTorch Profiler запустите отдельную ячейку. Поле `wall_ms_per_token` содержит среднее время на токен из отдельного прохода со свежим KV-кэшем.

```python
!.venv/bin/python -m benchmarks.profile --decode-tokens 32 --method rtn --torch-profiler
```

## Сравнение версий ядра

Для A/B-теста возьмите два сохранённых отчёта `--mode gemm` от разных коммитов. Выберите прогоны на одном GPU с одинаковыми параметрами и синтетическими входами. Укажите пути к файлам вместо `base.json` и `new.json`.

```python
!.venv/bin/python -m benchmarks.summary base.json new.json
```

Скрипт определяет версии по `environment.git.commit` и упорядочивает их по времени запуска `run.started_utc`.

В [Benchmark summary](../results/README.md#benchmark-summary) откройте таблицу `A/B`. Столбец `New / old` показывает отношение p50 нового ядра к p50 предыдущего при тех же размерах и формате zero point. Значение ниже 1 означает ускорение. В `FP16 new / old` - такое же отношение для FP16.
