# Запуск W4A16 в Google Colab

В новом ноутбуке выберите **Среда выполнения → Сменить среду выполнения → T4 GPU**. Для [зависимостей проекта](../requirements.txt) подойдёт Python 3.12 или 3.13. Каждый блок ниже выполняйте в отдельной ячейке.

```python
!nvidia-smi --query-gpu=name --format=csv,noheader
!python --version
```

## Установка и проверка

```python
!git clone --branch main https://github.com/AccessAndrei/triton-kernels-w4a16.git
%cd triton-kernels-w4a16
```

Установите зависимости в `.venv` и запустите тесты. Перед тестами проверьте параметры стенда в выводе - Tesla T4, CUDA 12.4 и Triton 3.2.0.

```bash
%%bash
set -e
python -m venv .venv --without-pip
python -m pip --python .venv install -r requirements.txt
.venv/bin/python -c "import torch, triton; print(torch.cuda.get_device_name(0), torch.version.cuda, triton.__version__)"
.venv/bin/python -m tests
```

## Бенчмарки

Ячейки ниже сохраняют [отчёты](../results/README.md#структура-json) в `results/run/`.

Для четырёх проекций на синтетических весах запустите `gemm`. Флаг `--repeats 3` задаёт три повтора для каждого размера и формата zero point.

```bash
%%bash
set -e
mkdir -p results/run
.venv/bin/python -m benchmarks --mode gemm --repeats 3 > results/run/gemm.json
```

Режим `course` загружает Llama-3.2-1B-Instruct и WikiText-2. В каждом прогоне бенчмарк сравнивает один [метод квантизации](../benchmarks/README.md#режимы-запуска) с FP16. Оставьте в цикле нужные методы.

```bash
%%bash
set -e
mkdir -p results/run
for method in rtn rtn_asym awq; do
  .venv/bin/python -m benchmarks --mode course --method "$method" > "results/run/$method.json"
done
```

## Benchmark summary

`benchmarks.summary` выведет таблицы в ячейке и сохранит результаты в `results/summary.json`.

```python
!.venv/bin/python -m benchmarks.summary results/run/*.json --json results/summary.json
```

Проверьте поле `reports` в `summary.json`. После полного прогона там четыре файла. Скачайте их вместе с `summary.json` через панель **Файлы** до завершения сессии.

[Структура JSON](../results/README.md#структура-json) · [Профилирование на T4](profiling.md)
