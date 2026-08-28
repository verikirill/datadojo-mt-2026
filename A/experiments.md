# Experiments Log

| Date | Run Details | Avg BLEU | VRAM (GB) | Remarks |
| --- | --- | --- | --- | --- |
| 2026-05-30 01:50 | Gemma-4-E2B-it + Smart Prompting (Greedy) | 47.4790 | 9.56 | 17.91s total for 6 examples, flawless visual quality, no conversational artifacts |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 0.0000 | 109.01 | Local Ollama, temp=0.0 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 0.0000 | 108.61 | Local Ollama, temp=0.0 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 0.0000 | 108.51 | Local Ollama, temp=0.0 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 0.0000 | 108.47 | Local Ollama, temp=0.0 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 0.0000 | 116.63 | Local Ollama, temp=0.0 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 16.6667 | 108.64 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 16.6667 | 108.96 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 0.0000 | 12.26 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 4.5404 | 120.82 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 22.0583 | 108.21 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen-claude:latest | 0.0000 | 225.38 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen-claude:latest | 0.0000 | 270.78 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 21.1446 | 115.47 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 46.2097 | 133.87 | Local Ollama, temp=0.1 |

## Ollama Models Benchmark

| Model Name | Avg BLEU | Total Time (s) | Remarks |
| --- | --- | --- | --- |
| qwen3.5:9b | 52.7189 | 130.59 | Local Ollama, temp=0.1 |

## GGUF + llama-cpp-python Transition (Hypothesis 2.1)
- **Model**: `Qwen3.5-9B-Q6_K.gguf` (7.46 GB, downloaded via `download_gguf.py` from `unsloth/Qwen3.5-9B-GGUF`)
- **Engine**: `llama-cpp-python` (with CUDA/GGML GPU acceleration)
- **Features**:
  1. Strict SYSTEM_PROMPT.
  2. Few-shot examples in context.
  3. Clean text post-processing without any hardcoding.
  4. Fully autonomous and internet-free, ready for Yandex server submission.
