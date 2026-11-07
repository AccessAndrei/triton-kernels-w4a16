# T4 и Hopper: что переносится в W4A16

NVIDIA T4 — GPU архитектуры Turing с compute capability 7.5, 16 GB GDDR6 и паспортной пропускной способностью около 320 GB/s. Это доступная платформа проекта; реальные latency и throughput проектных kernels пока не измерены. [Спецификация T4](https://www.nvidia.com/en-sg/data-center/tesla-t4/), [список compute capability](https://developer.nvidia.com/cuda/gpus).

## Общая модель GPU

В [статье Aleksa Gordić о matmul](https://www.aleksagordic.com/blog/matmul) используется Hopper. На T4 по-прежнему полезны иерархия памяти, деление работы на tiles, повторное использование данных, coalescing, bank conflicts, occupancy и анализ числа регистров. Практический вопрос тот же: сколько данных нужно переместить для полезной работы и какие инструкции реально выполнил kernel.

Сами параметры GPU отличаются. На Turing global memory T4 находится в GDDR6, а не HBM; используются L2, L1/shared memory и регистры. На SM доступны 64K 32-битных регистров, до 32 resident warps и до 64 KB shared memory; для некоторых shared-memory allocations выше 48 KB нужен opt-in. Размер тайла и число одновременно выполняемых блоков следует подбирать для конкретного kernel. [NVIDIA Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html).

## Инструкции и поколения

| Механизм | T4 / Turing | Что меняется при переходе с Hopper |
| --- | --- | --- |
| FP16 Tensor Core MMA | Аппаратно доступен с FP16 входами и FP32 или FP16 accumulation | Компилятор и конкретный kernel должны его использовать; проверить generated code. |
| BF16 Tensor Core MMA | Нет native BF16 MMA | Для основного эксперимента выбраны FP16 активации; BF16 MMA требует более нового поколения. |
| `cp.async` global → shared | Нет аппаратной инструкции | PTX `cp.async` требует sm80+; переносить Ampere/Hopper pipeline напрямую нельзя. |
| TMA и WGMMA | Нет | TMA введён в CC 9.0; Hopper WGMMA использует архитектурно специфичный путь sm90a. |
| CTA clusters и distributed shared memory | Нет Hopper-механизма | Обычные блоки и shared memory остаются доступными; схему обмена надо проектировать под Turing. |

Подробности: [Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html), [PTX ISA](https://docs.nvidia.com/cuda/archive/11.5.1/parallel-thread-execution/index.html), [асинхронные копирования CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html), [PTX target features](https://docs.nvidia.com/cuda/archive/12.0.1/pdf/ptx_isa_8.0.pdf). Отсутствие специальных инструкций не отменяет обычных загрузок или программного планирования, но меняет допустимую реализацию.

## INT4 в спецификации и W4A16

W4A16 означает четырёхбитное хранение весов и 16-битные активации. В рассматриваемом варианте код веса извлекается и деквантуется к FP16 внутри вычисления, затем участвует в FP16 matmul; тип accumulation оговаривается отдельно. Формат scales, group size и сам алгоритм квантизации остаются предметом выбора.

У T4 есть также **целочисленные** Tensor Core операции для INT4 × INT4 с INT32 accumulation. Паспортные 260 INT4 TOPS относятся к этому режиму и не являются потолком W4A16 с FP16 активациями. Наличие FP16 Tensor Cores само по себе не гарантирует их использования в конкретном Triton kernel. [NVIDIA T4](https://www.nvidia.com/en-sg/data-center/tesla-t4/), [Turing Tensor Core operations](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html#tensor-core-operations).

## Следствия для разработки

- Выбирать tile, число warps и порядок загрузок по конкретным формам, с учётом регистров и shared memory; Hopper-конфигурация не является готовой настройкой T4.
- Проверять по PTX/SASS инструкции именно рассматриваемого GEMM и измерять с теми же данными и dtype, что у baseline. Путь компилятора описан в [заметке о стеке](t4_stack_compatibility.md).
- Использовать roofline как модель гипотез, а не как предсказание результата: распаковка, scales, фактические обращения к памяти, cache и launch overhead меняют картину. Методика — в [benchmarking](benchmarking.md).
- Текущий [Nsight Compute поддерживает Turing](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/gpu-support.html), но доступ к аппаратным счётчикам зависит от настроек хоста. Если counters недоступны, это ограничивает объяснение производительности, а не заменяет проверку корректности.
