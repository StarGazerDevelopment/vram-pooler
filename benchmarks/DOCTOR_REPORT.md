# Local LLM Hardware Doctor Report

Generated: 2026-12-21 15:31:07

## Hardware

- CPU: AMD Ryzen 5 7530U with Radeon Graphics (6 physical / 12 logical)
- RAM: 13.86 GB total, 5.85 GB available
- GPU: AMD Radeon (TM) Graphics (AMD), 2.0 GB, integrated=True

## Measured Memory Bandwidth

- Copy (read+write): 22.86 GB/s
- Streaming (read+FMA, decode proxy): 28.88 GB/s

## Verdict

- Target 70.0B @ Q4_K_M: NOT ACHIEVABLE ON THIS HARDWARE
- Estimated decode speed: 0.698 tok/s (theoretical max 0.735 tok/s)
- Bandwidth needed for 100.0 tok/s: 4137.89 GB/s; measured streaming bandwidth: 28.88 GB/s (143.28x short)

## Model Fitting and Speed Estimates

- Largest model that fits: Qwen2.5-14B-Instruct
- Largest meeting 20 tok/s estimate: Qwen2.5-0.5B-Instruct
- Qwen2.5-14B-Instruct (14.7B) Q2_K 5.12 GB -> ~5.359 tok/s
- Phi-4-14B (14.7B) Q2_K 5.12 GB -> ~5.359 tok/s
- Gemma-2-9B-it (9.2B) Q4_K_M 5.17 GB -> ~5.307 tok/s
- Llama-3.1-8B-Instruct (8.0B) Q5_K_M 5.28 GB -> ~5.196 tok/s
- Qwen2.5-7B-Instruct (7.6B) Q6_K 5.81 GB -> ~4.722 tok/s

## Installed Ollama Models

- llama3.2:3b | 1.88 GB | 3.2B | Q4_K_M
- llama3.2:1b | 1.23 GB | 1.2B | Q8_0
- qwen2.5:0.5b | 0.37 GB | 494.03M | Q4_K_M
- smollm2:135m | 0.25 GB | 134.52M | F16

## Next Steps

- Run 'tune --model <model>' to sweep thread/context settings for your model.
- Run 'ollama-suite --model <model> --reps 3' to measure real decode speed.
- For repetitive outputs, try 'spec-bench --model <gguf>' (ngram self-speculation).
