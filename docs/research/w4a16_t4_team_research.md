# Исследование W4A16

Материалы сводного исследования разнесены по темам. Актуальная точка входа — [навигатор документации](../README.md): там указано, что читать для квантизации, GEMM, окружения, стенда, интеграции и fusion.

- [Архитектура T4 и Hopper](gpu_architecture.md)
- [Окружение и совместимость](t4_stack_compatibility.md)
- [Методы квантизации](quantization.md)
- [Packing и GemLite](packing_and_gemlite.md)
- [Разработка Triton-kernels](triton_kernels.md)
- [Benchmark и профилирование](benchmarking.md)
- [Интеграция и perplexity](model_integration_and_evaluation.md)
- [Fusion](fusion.md)

Алгоритм квантизации и группировка не выбраны. Ранее рассмотренные RTN и конкретные параметры групп не являются принятыми решениями проекта.
