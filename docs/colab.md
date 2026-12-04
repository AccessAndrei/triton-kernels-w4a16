# Запуск на Colab T4

## 1. Выбрать GPU

Открой новый ноутбук Colab и выбери **Среда выполнения → Сменить среду выполнения → T4 GPU**. Запусти ячейку и проверь, что она показывает `Tesla T4` или `NVIDIA T4` и Python 3.12 или 3.13. [Версии Colab](https://research.google.com/colaboratory/runtime-version-faq.html)

```python
!nvidia-smi --query-gpu=name --format=csv,noheader
!python --version
```

## 2. Получить код и установить зависимости

Для запуска требуется ветка с реализованными компонентами выбранного режима. В примере указана `main`. [Точки реализации](../README.md#quantization-pipeline)

```python
!git clone --branch main https://github.com/AccessAndrei/triton-kernels-w4a16.git
%cd triton-kernels-w4a16
!python -m venv .venv --without-pip && python -m pip --python .venv install -r requirements.txt
```

Команды ниже вызывают Python из `.venv`. В нём установлены PyTorch с CUDA 12.4 и Triton 3.2 с поддержкой tensor cores T4. [Зависимости](../requirements.txt) · [Поддержка Turing в Triton 3.2.0](https://github.com/triton-lang/triton/blob/v3.2.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L22-L36)

## 3. Запустить бенчмарк

Синтетический прогон требует реализации GEMM. В JSON сохраняются latency, ошибка и размер весов для четырёх размеров проекций Llama-3.2-1B при `M` из `--rows`, со скалярным и групповым zero point (`--zero-point`).

```python
!mkdir -p results
!.venv/bin/python -m benchmarks --mode gemm > results/gemm-t4.json
```

Полный прогон загружает Llama-3.2-1B-Instruct и WikiText-2. В JSON записываются latency и ошибка GEMM, ошибка квантизации, throughput генерации, perplexity, размер весов и память для FP16 и W4A16. `--method dense` измеряет только FP16.

```python
!.venv/bin/python -m benchmarks --mode course --method dense > results/dense-t4.json
!.venv/bin/python -m benchmarks --mode course --method rtn > results/rtn-t4.json
!.venv/bin/python -m benchmarks --mode course --method rtn_asym > results/rtn-asym-t4.json
!.venv/bin/python -m benchmarks --mode course --method awq > results/awq-t4.json
```

Для каждого полного прогона требуется реализация соответствующего метода. `--repeats 3` повторяет каждый замер времени три раза в одном процессе. Прогресс отображается в выводе ячейки. JSON можно скачать через панель **Файлы** в Colab. [Поля JSON-отчёта](../results/README.md)

Сводка отчётов в Markdown-таблицах, включая before/after для отчётов `--mode gemm` разных коммитов:

```python
!.venv/bin/python -m benchmarks.summary results/*.json --json results/summary.json
```

[Сводка и A/B](../README.md#summary-and-ab) · [Профилирование](profiling.md)

Для полного набора тестов `!.venv/bin/python -m tests` требуются GEMM, INT4 packing и RTN quantize+pack.
