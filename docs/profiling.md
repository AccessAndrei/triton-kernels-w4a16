# Профилирование на Colab T4

`python -m benchmarks.profile` готовит один вызов проекции или decode Llama-3.2-1B и выделяет замеряемый участок: NVTX range `w4a16-profile` между `cudaProfilerStart` и `cudaProfilerStop`. Warmup, autotune GEMM, тюнер GEMV и замеры времени идут до участка, поэтому `ncu --profile-from-start off` и `nsys --capture-range=cudaProfilerApi` записывают только его. Команды выполняются из корня репозитория после шагов 1-2 [запуска на Colab](colab.md). [Код](../benchmarks/profile.py)

## 1. Профиль без Nsight

`--kernel gemv` вызывает `linear_w4a16` с `M = 1`, `--kernel gemm` - с `M > 1`, `--kernel dense` - `F.linear` (cuBLAS FP16) на деквантизованных весах той же формы. Веса синтетические, как в `--mode gemm`. `--zero-point grouped` включает zero points `uint8 [K/G, N]` вместо скалярного `8`.

```python
!mkdir -p results
!.venv/bin/python -m benchmarks.profile --kernel gemv --n 2048 --k 2048 --torch-profiler > results/profile-gemv-2048x2048.json
!.venv/bin/python -m benchmarks.profile --kernel gemm --n 2048 --k 2048 --m 128 --torch-profiler > results/profile-gemm-128x2048x2048.json
!.venv/bin/python -m benchmarks.profile --kernel dense --n 2048 --k 2048 --m 1 --torch-profiler > results/profile-dense-1x2048x2048.json
```

С `--torch-profiler` замеряемый участок оборачивается в `torch.profiler` (CPU и CUDA), а в stderr выводятся две таблицы `key_averages`: по времени CUDA и по числу вызовов.

| Поле JSON | Содержимое |
| --- | --- |
| `path` | `gemv`, `gemm`, `gemm_config` (тайл autotune с `--packed-load`) или `dense`. `gemm` при `M = 1` значит, что тюнер GEMV не нашёл валидного конфига. |
| `selected_config` | Конфиг из `tuning_report()`: запись autotune GEMM для `(M_BUCKET, N, K)` или конфиг тюнера GEMV с `t_gpu_ms` и `t_host_ms`. После fallback - безопасный конфиг и причина. |
| `compiled[]` | Кернелы одного вызова (`w4a16_gemm_kernel`, `w4a16_gemv_kernel`, `_splitk_reduce_kernel`): `grid`, `n_regs`, `n_spills`, `shared_bytes`, `num_warps`, `num_stages`, `ptx_mma_sync`. |
| `compiled[].occupancy` | Теоретическая occupancy, блоки на SM, лимитирующий ресурс `limited_by`, `waves` = блоки grid / (блоки на SM × число SM). |
| `sm_limits` | Лимиты SM. `from_torch` - из `torch.cuda.get_device_properties`, `assumed_sm75` - принятые значения sm_75. |
| `latency` | `do_bench`, p50/p90 в µs. L2 очищается перед каждым запуском. |
| `host_us_per_call` | Wall clock на вызов при запусках подряд: max(накладные запуска, время GPU с тёплым L2). |
| `ideal_dram_bytes`, `effective_gbps` | Трафик DRAM при однократном чтении входов и записи выхода. Он же, делённый на p50. |
| `torch_profiler` | `kernel_launches_per_iter`, `gpu_kernel_us_per_iter`, `gpu_ops_per_iter` по именам. Итерация - вызов или токен decode. Без флага `null`. |
| `tuning`, `environment` | Полный `tuning_report()`. Commit, пакеты и GPU, как в отчётах бенчмарка. |

Occupancy считается по правилам CUDA Occupancy Calculator. Для sm_75 приняты 64K 32-битных регистров на SM с выделением по 256 регистров на warp в каждой из 4 sub-partitions, 16 блоков на SM и 64 KB shared memory на SM с шагом 256 B без резерва на блок. Число SM, warp size и максимум потоков на SM (1024, то есть 32 warps) берутся из torch. Achieved occupancy измеряет только ncu.

Участок `--torch-profiler` идёт без очистки L2. INT4-коды `2048 × 2048` занимают 2 MiB и помещаются в L2 T4 (4 MB), поэтому `gpu_kernel_us_per_iter` может быть меньше `latency`.

## 2. ncu и nsys на Colab

Проверь, есть ли бинарники и какой драйвер стоит.

```python
!which ncu nsys; find /usr/local /opt/nvidia -type f \( -name ncu -o -name nsys \) 2>/dev/null
!nvidia-smi --query-gpu=name,driver_version --format=csv
```

Если их нет, поставь из CUDA-репозитория NVIDIA. Версию выбери из вывода `apt-cache search`: она должна поддерживать Turing и драйвер из `nvidia-smi`.

```bash
%%bash
. /etc/os-release
wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu$(echo "$VERSION_ID" | tr -d .)/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb && apt-get update -qq
apt-cache search --names-only '^nsight-(compute|systems)-[0-9]'
```

```python
!apt-get install -y -qq nsight-compute-<версия> nsight-systems-<версия>
%env NCU=<путь к ncu из find>
%env NSYS=<путь к nsys из find>
```

Команды ниже вызывают `${NCU:-ncu}` и `${NSYS:-nsys}`, так что `%env` нужен, только если бинарников нет в `PATH`.

ncu читает аппаратные счётчики GPU. Если на хосте доступ к ним разрешён только администратору, ncu завершается с `ERR_NVGPUCTRPERM`, и из ноутбука это не исправить. nsys с `-t cuda,nvtx,osrt` счётчики не читает. Fallback для кернелов: `--torch-profiler` (запуски и время кернелов), `compiled[]` (регистры, spills, shared memory, теоретическая occupancy, `mma.sync`) и `latency` из `do_bench`. [ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

`--torch-profiler` не совмещается с ncu и nsys: все три используют CUPTI. Тайминги в JSON под ncu и nsys искажены, их берут из запуска без профайлера.

## 3. Nsight Compute: кернелы

Для ncu хватает одного вызова в участке (`--iters 1`). `-c` ограничивает число записанных кернелов: у GEMV с `REDUCE=1` вызов состоит из `w4a16_gemv_kernel` и `_splitk_reduce_kernel`. У `dense` фильтра `-k` нет: в участке только кернелы cuBLAS от `F.linear`. Для сравнения с GEMV используется `--kernel dense --m 1`. `--log-file` уводит вывод ncu из stdout, и JSON остаётся чистым.

```bash
%%bash
NCU=${NCU:-ncu}
OPTS="--target-processes all --profile-from-start off --set full --clock-control none -f"
$NCU $OPTS -k 'regex:w4a16_gemv_kernel|_splitk_reduce_kernel' -c 2 \
  -o results/ncu-gemv-2048x2048 --log-file results/ncu-gemv-2048x2048.log \
  .venv/bin/python -m benchmarks.profile --kernel gemv --n 2048 --k 2048 --iters 1 > results/ncu-gemv-2048x2048.json
$NCU $OPTS -k regex:w4a16_gemm_kernel -c 1 \
  -o results/ncu-gemm-128x2048x2048 --log-file results/ncu-gemm-128x2048x2048.log \
  .venv/bin/python -m benchmarks.profile --kernel gemm --n 2048 --k 2048 --m 128 --iters 1 > results/ncu-gemm-128x2048x2048.json
$NCU $OPTS -c 4 \
  -o results/ncu-dense-128x2048x2048 --log-file results/ncu-dense-128x2048x2048.log \
  .venv/bin/python -m benchmarks.profile --kernel dense --n 2048 --k 2048 --m 128 --iters 1 > results/ncu-dense-128x2048x2048.json
```

- `--clock-control none` оставляет boost-частоты, как в `do_bench`. По умолчанию ncu фиксирует base clock. В A/B двух версий кернела режим частот должен совпадать.
- ncu по умолчанию очищает кэши перед замером (`--cache-control all`), так что веса читаются из DRAM.
- Autotune и тюнер GEMV работают и под профайлером, а тюнер GEMV учитывает host time. Поэтому `selected_config` в JSON рядом с отчётом сверяется с JSON запуска без профайлера.
- `--set full` можно заменить секциями и метриками из таблицы ниже, например `--section SpeedOfLight --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis --section LaunchStats --section Occupancy --section WarpStateStats --section InstructionStats --metrics dram__bytes_read.sum,dram__bytes_write.sum`. Список секций: `$NCU --list-sections`. Метрики T4 (TU104): `$NCU --query-metrics --chip tu104`.

Отчёт читается в CLI или в Nsight Compute GUI: `.ncu-rep` скачивается через панель **Файлы**, а в GUI один отчёт можно назначить baseline для другого.

```bash
%%bash
NCU=${NCU:-ncu}
$NCU --import results/ncu-gemv-2048x2048.ncu-rep --page details
$NCU --import results/ncu-gemv-2048x2048.ncu-rep --page raw --csv \
  --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
```

`--packed-load 0|1` (только `--kernel gemm`) берёт выбранный autotune-тайл (`BLOCK_*`, `SPLIT_K`, `num_warps`) и меняет только `PACKED_LOAD`. Кернел запускается напрямую через `_launch_gemm_config`, поэтому сравниваются `latency` и метрики ncu, а не `host_us_per_call`.

```bash
%%bash
NCU=${NCU:-ncu}
for pl in 0 1; do
  $NCU --target-processes all --profile-from-start off --set full --clock-control none -f \
    -k regex:w4a16_gemm_kernel -c 1 -o results/ncu-gemm-128x2048x2048-pl$pl --log-file results/ncu-gemm-pl$pl.log \
    .venv/bin/python -m benchmarks.profile --kernel gemm --n 2048 --k 2048 --m 128 --packed-load $pl --iters 1 \
    > results/ncu-gemm-128x2048x2048-pl$pl.json
done
```

## 4. Nsight Systems: decode

`--decode-tokens N` загружает Llama-3.2-1B-Instruct той же ревизии, что и `--mode course`, и квантует её методом `--method`. С `dense` модель остаётся в FP16, AWQ калибруется на WikiText-2 train. Prompt из 128 токенов WikiText-2 test заполняет KV-cache, после 3 warmup-шагов участок декодирует N токенов greedy. Каждый шаг внутри участка - NVTX range `w4a16-decode-step`.

```bash
%%bash
NSYS=${NSYS:-nsys}
for method in dense rtn; do
  $NSYS profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
    --sample=none --cpuctxsw=none --force-overwrite true -o results/nsys-decode-$method \
    .venv/bin/python -m benchmarks.profile --decode-tokens 32 --method $method > /dev/null
  $NSYS stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum results/nsys-decode-$method.nsys-rep
done
```

Число запусков и время кернелов на токен без nsys:

```python
!.venv/bin/python -m benchmarks.profile --decode-tokens 32 --method rtn --torch-profiler > results/profile-decode-rtn.json
```

- `nvtx_sum`: у `w4a16-decode-step` 32 экземпляра. Среднее - время CPU на токен, потому что NVTX range отмечается на CPU.
- `cuda_gpu_kern_sum`: `Instances / 32` - запуски кернела на токен, `Total Time / 32` - время GPU на токен. Если сумма по кернелам меньше среднего `w4a16-decode-step`, GPU простаивает между кернелами.
- `cuda_api_sum`: `cudaLaunchKernel`, `cuLaunchKernel`, `cuLaunchKernelEx` - число запусков на токен (`Num Calls / 32`) и их среднее время на CPU.
- Промежутки между кернелами: `$NSYS stats --report cuda_gpu_trace --format csv -o results/nsys-decode-rtn results/nsys-decode-rtn.nsys-rep` выводит начало и длительность каждого кернела. Те же промежутки видны на timeline в Nsight Systems GUI.
- Имена отчётов: `$NSYS stats --help-reports`. В старых nsys они называются `gpukernsum`, `cudaapisum`, `nvtxsum`, `gputrace`.

Проекция W4A16 в decode делает 1 запуск GEMV или 2 при `REDUCE=1`. Конфиг по каждой форме записан в `tuning.gemv.tuned` в JSON. Прогон `--method dense` показывает, сколько запусков на токен приходится на всё, кроме проекций.

## 5. Гипотезы и метрики

| Гипотеза | Что смотреть | Что её подтверждает |
| --- | --- | --- |
| Упор в DRAM bandwidth | `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `dram__bytes_read.sum` против `ideal_dram_bytes.read`, `gpu__time_duration.sum`, `effective_gbps` | Throughput близок к пику, `dram__bytes_read.sum` ≈ ideal. Если байт заметно больше ideal, данные перечитываются (X, scales, промахи L2). Если байты ≈ ideal, а throughput далёк от пика, кернел упирается в латентность или параллелизм: см. occupancy и waves. |
| Tensor cores | `sm__inst_executed_pipe_tensor.sum`, `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`, `ptx_mma_sync`, `tuning.dot_uses_tensor_cores` | У GEMM `mma.sync` в PTX и ненулевые tensor-инструкции. Ноль значит, что `tl.dot` опущен в FMA. Низкая загрузка tensor pipe при высокой DRAM указывает на память, при высоких ALU/FMA - на распаковку. GEMV `tl.dot` не использует, tensor-инструкций у него нет. |
| Occupancy | `sm__warps_active.avg.pct_of_peak_sustained_active` (achieved), `sm__maximum_warps_per_active_cycle_pct` (theoretical), `launch__occupancy_limit_registers`, `launch__occupancy_limit_shared_mem`, `launch__occupancy_limit_warps`, `launch__occupancy_limit_blocks`, `launch__waves_per_multiprocessor`, `compiled[].occupancy` | Theoretical из ncu совпадает с JSON, лимит - тот же ресурс. Если achieved заметно ниже theoretical при `waves` < 1, блоков мало для 40 SM. |
| Регистры и spills | `launch__registers_per_thread`, `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`, `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum`, `n_regs`, `n_spills` | `n_spills` > 0 и ненулевой local-трафик. Минимальный лимит occupancy - `launch__occupancy_limit_registers`. |
| Стоимость распаковки весов | `sm__issue_active.avg.pct_of_peak_sustained_active`, `sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active`, `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active`, `smsp__inst_executed.sum`, `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`, `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`, `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum`, stall reasons в WarpStateStats | Высокая загрузка issue slots и ALU при DRAM ниже пика: время уходит на инструкции распаковки. Для PACKED_LOAD отчёты `--packed-load 0` и `1` с одним тайлом: при 0 каждое слово грузится для 8 строк K, поэтому запросов LSU больше при близком `dram__bytes_read.sum`. При 1 запросов меньше, но `tl.reshape` может добавить wavefronts shared memory. Сравниваются `gpu__time_duration.sum`, requests и sectors / requests. |
| Накладные split-K | `gpu__time_duration.sum` у `_splitk_reduce_kernel` против `w4a16_gemv_kernel`, `lts__t_sectors_op_write.sum`, `dram__bytes_write.sum` против `ideal_dram_bytes.write`, `l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum`, `selected_config.SPLIT_K`, `REDUCE`, `t_gpu_ms`, `t_host_ms` | При `REDUCE=1` второй кернел и его запуск занимают заметную долю вызова. При редукции в кернеле добавляются запись и чтение workspace `SPLIT_K × M × N × 4` B и атомики счётчиков. |
| Накладные запуска в decode | `cuda_gpu_kern_sum` (Instances / N), `cuda_api_sum` (число и среднее время запусков), `nvtx_sum` (`w4a16-decode-step`), промежутки в `cuda_gpu_trace`, `torch_profiler.kernel_launches_per_iter`, `torch_profiler.gpu_kernel_us_per_iter`, `wall_ms_per_token` | Время кернелов на токен заметно меньше `wall_ms_per_token` и среднего шага NVTX, а промежутки между кернелами сопоставимы со временем запуска на CPU. Тогда decode упирается в host. |

## 6. A/B с предыдущей реализацией

Изменение кернела сравнивается с base commit `2a014fd` одинаковыми командами `--mode gemm` в одной сессии Colab. Base разворачивается через `git worktree` рядом с текущим checkout. В worktree копируется текущий `benchmarks/`, чтобы CLI (`--repeats`) и поля отчёта совпадали, а `w4a16/` остаётся из base. Кернелы base не меняются; отсутствие `tuning_report()` в base CLI обрабатывает сам (`kernel_tuning.available = false`). `environment.git` пишется из каталога с `benchmarks/`, поэтому отчёт base получает commit `2a014fd` с пометкой dirty. Новую версию нужно закоммитить: summary различает версии по `environment.git.commit`.

```bash
%%bash
git worktree add --detach ../w4a16-base 2a014fd
rm -rf ../w4a16-base/benchmarks && cp -r benchmarks ../w4a16-base/
```

Base запускается первым: summary упорядочивает версии по времени запуска и считает первую старой.

```bash
%%bash
PY=$PWD/.venv/bin/python
(cd ../w4a16-base && $PY -m benchmarks --mode gemm --repeats 3) > results/gemm-base.json
$PY -m benchmarks --mode gemm --repeats 3 > results/gemm-new.json
$PY -m benchmarks.summary results/gemm-base.json results/gemm-new.json
```

Таблица before/after содержит p50 W4A16 старой и новой версии и их отношение по проекциям, zero point и M. FP16 baseline от кернела не зависит, поэтому его отношение служит контролем дрейфа GPU между прогонами.

С `2a014fd` режим `--mode course` не запускается: в base нет `METHOD_LABELS` и аргумента `info` у `quantize_model`. Если у обоих коммитов `benchmarks/` и API методов уже текущие, worktree используется без копирования `benchmarks/`, а команды те же (`--mode course --method awq --repeats 3`). Отчёты `--mode course` одного метода summary объединяет независимо от версии, поэтому каждую версию сводят отдельным вызовом `python -m benchmarks.summary`.

`benchmarks.profile` использует API текущего launcher (`tuning_report`, `_launch_gemm_config`, `_GEMV_CFG`) и в worktree base не запускается. Worktree удаляется командой `git worktree remove --force ../w4a16-base`.
