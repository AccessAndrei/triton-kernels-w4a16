# W4A16 Triton kernels

Проект по Efficient NN: Triton-kernels для квантизации FP16-весов в INT4 и умножения FP16-активаций на INT4-веса. Библиотечный baseline — GemLite; модель для экспериментов — Llama-3.2-1B-Instruct.

## Окружение

Работаем на **NVIDIA Tesla T4, 16 GB, sm75**.

| Компонент | Версия |
| --- | --- |
| ОС | Linux x86-64 |
| Python | 3.11 |
| PyTorch | 2.6.0+cu124 |
| CUDA runtime | 12.4 |
| Triton | 3.2.0 |
| GemLite | 0.4.4 |

Установка на Linux с Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
```

## Полный пайплайн задания

![Полный пайплайн: kernels, формат GemLite, сравнения и интеграция в модель](docs/diagrams/weight_lifecycle.svg)

[Исходник draw.io](docs/diagrams/weight_lifecycle.drawio) · [Входы и выходы двух kernels](docs/diagrams/kernel_runtime.drawio)

Исследования по темам и маршруты чтения для участников — в [docs](docs/README.md). Границы интерфейсов — в [описании](docs/w4a16_interface_proposal.md).
