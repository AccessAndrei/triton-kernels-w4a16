# Стек T4: версии и границы подтверждённого

Для проекта выбраны Linux x86-64, Python 3.11, PyTorch 2.6.0+cu124, Triton 3.2.0 и GemLite 0.4.4. Установка описана в [README](../../README.md), основные версии закреплены в [requirements.txt](../../requirements.txt). Локальной GPU-проверки этой комбинации для задачи проекта ещё не было. Выбор метода квантизации и размера группы остаётся открытым.

## Почему важна версия Triton

T4 имеет compute capability 7.5. Её FP16 Tensor Cores и поддержка их компилятором — разные вопросы. У текущего [upstream Triton](https://github.com/triton-lang/triton/blob/main/README.md#compatibility) заявлена NVIDIA compute capability 8.0 и выше.

| Версия | Что видно в исходнике | Практический смысл |
| --- | --- | --- |
| 3.2.0 | Для CC 75 выбирается MMA v2 с отдельной minor version | Путь для Tensor Cores предусмотрен, но не гарантирован для любого kernel и формы. |
| 3.3.0 | `BlockedToMMA` при CC < 80 возвращает отказ и сообщает о FMA fallback | Запуск `tl.dot` сам по себе не означает использование Tensor Cores. |

Сравните исходники [Triton 3.2.0](https://github.com/triton-lang/triton/blob/v3.2.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp) и [3.3.0](https://github.com/triton-lang/triton/blob/v3.3.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp). [PR #5066](https://github.com/triton-lang/triton/pull/5066) появился в основной ветке раньше выпуска 3.2, но release tag 3.2 сохранил прежний путь: дата merge не равна границе релизов. Попытка восстановить Turing MMA в современном upstream [PR #9970](https://github.com/triton-lang/triton/pull/9970) была закрыта; сопровождение старых GPU описано как best effort.

В [vLLM issue #60821](https://github.com/vllm-project/vllm/issues/60821) пользователь сообщает о проверке на T4: минимальный FP16 `tl.dot` с Triton 3.1.0 выдавал `mma.sync`, а с 3.7.1 — FMA. Сам скрипт probe в issue не опубликован. Это свидетельство об отдельных версиях и примере, а не проверка выбранного W4A16 kernel. В [Triton issue #5557](https://github.com/triton-lang/triton/issues/5557) пользователь T4 также сообщает, что замена FP32 входов примера на FP16 позволила ему работать.

## Зависимости и установка

Метаданные [torch 2.6.0](https://pypi.org/pypi/torch/2.6.0/json) закрепляют Triton 3.2.0 для соответствующей Linux-платформы. [GemLite 0.4.4](https://pypi.org/pypi/gemlite/0.4.4/json) требует Triton не ниже 3.1.0; его [setup.py](https://github.com/dropbox/gemlite/blob/87d66b1748853478e26bd81e11bac837c50fa28d/setup.py) импортирует `torch` уже при сборке. Поэтому сначала устанавливается PyTorch из [официального CUDA 12.4 index](https://pytorch.org/get-started/previous-versions/#v260), затем зависимости проекта с `--no-build-isolation`. `pip check` проверяет объявленные зависимости, но не правильность GPU-вычислений.

Зафиксированы верхнеуровневые версии, не полный lock транзитивных пакетов. Запишите driver, Python, PyTorch, CUDA runtime, Triton, GemLite и фактический `ptxas` в результатах запуска. CUDA runtime в wheel, установленный toolkit и версия driver — разные компоненты.

## Что известно о GemLite на T4

В [bonginn/llm-acceleration](https://github.com/bonginn/llm-acceleration/tree/7873076b46bb5b7c3432ddaa707f32674d16fdc2) автор описывает Llama inference на T4 с GemLite 0.4.4. Его [requirements](https://github.com/bonginn/llm-acceleration/blob/7873076b46bb5b7c3432ddaa707f32674d16fdc2/requirements.txt) и [inference.py](https://github.com/bonginn/llm-acceleration/blob/7873076b46bb5b7c3432ddaa707f32674d16fdc2/inference.py) относятся к другому стеку: torch 2.7, Triton 3.3 и HQQ. Это сообщение о работающем pipeline, а не доказательство MMA для нашего GEMM или производительности выбранной пары версий.

В GemLite 0.4.4 `pack()` принимает распакованные коды и сам формирует packed weights; готовый `int32` нельзя просто передать туда повторно. Подключение готовых буферов и metadata к библиотечному пути — задача будущего связующего кода и требует проверки. См. [исходник релиза](https://github.com/dropbox/gemlite/blob/87d66b1748853478e26bd81e11bac837c50fa28d/gemlite/core.py). Для сравнений нужно явно фиксировать dtype accumulator и фактически выбранный GEMM или split-K путь; одна настройка accumulator не доказывает одинакового округления всех путей.

## Проверка на выбранной машине

1. Проверить, что CUDA доступна и устройство действительно T4 с CC 7.5; сохранить версии окружения.
2. Запустить FP16 PyTorch matmul и небольшой Triton `tl.dot`, затем свою и библиотечную W4A16 реализацию на одинаковых весах и требуемых формах.
3. Сверить результат с независимым reference и проверить PTX/SASS для конкретного GEMM на MMA/HMMA. GEMV может использовать иной путь, поэтому отсутствие MMA в GEMV само по себе не ошибка.
4. Только после correctness и warmup измерить скорость. При несовместимости зафиксировать версию, форму и минимальный воспроизводимый пример; успех установки не является GPU-тестом.

Для современного стека существует сторонний [fork Triton 3.6 для sm7x](https://github.com/Peuqui/triton/releases/tag/v3.6.0-sm7x.2adbae8bc2). [Авторские проверки](https://github.com/1CatAI/1Cat-vLLM/pull/1282) выполнены в том числе на Quadro RTX 8000 с sm75, а не на T4 с GemLite; fork не заменяет проверку выбранного окружения. Совместимость с проектом и качество любых оптимизаций не измерялись.

## Другие исследованные реализации

Ограничение исходного [IST-DASLab Marlin](https://github.com/IST-DASLab/marlin) на SM80+ не распространяется автоматически на все реализации с этим названием. В vLLM [PR #29901](https://github.com/vllm-project/vllm/pull/29901) добавил отдельный SM75-путь; [таблица совместимости](https://docs.vllm.ai/en/latest/features/quantization/) указывает Turing с исключением MXFP4. В исходном PR обсуждается FP16 accumulation, поэтому точность, сборку и режим конкретной версии нужно проверять. Этот CUDA-backend может быть дополнительным контролем, но не заменяет собственные Triton-kernels или выбранный GemLite baseline.

При поиске также проверялся [rightpunchChen/edgeAI_final_report](https://github.com/rightpunchChen/edgeAI_final_report/tree/80ba5c34ba9285c9a3161ec69270c6bf59dbe145). Его окружение включает GemLite, но опубликованный основной запуск использует vLLM GPTQ. Он не служит подтверждением выполнения GemLite kernel только на основании списка установленных пакетов.
