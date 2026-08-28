# Experiments Log - Task B

## 2026-05-30: Hypothesis 1 - NLLB-200 for Low-Resource Translation
- **Model**: `facebook/nllb-200-distilled-600M`
- **Reasoning**: NLLB-200 (No Language Left Behind) supports Russian (`rus_Cyrl`) and Abkhazian (`abk_Cyrl`). The distilled 600M version is lightweight, extremely fast, runs well within 16GB VRAM, and easily translates 515 examples in under 1 minute (well below the 30-minute limit).
- **Strategy**: Fine-tune via LoRA (PEFT), with mixed-precision `fp16` and gradient accumulation.
- **Validation Metric**: BLEU score calculated on `val.json` (10,284 pairs) or a subset during testing.

## Runs

### Run 1: Dry Run / Smoke Test (1 Epoch, 100 pairs)
- **Parameters**: `epochs=1`, `batch_size=4`, `lr=5e-4`
- **Result**: `Avg BLEU = 0.19` (smoke test passed successfully without OOM, saved and merged weights offline)
- **Status**: SUCCESS


### L1 full-FT NLLB-600M (1ep, bs16, lr0.0001)
- best val BLEU = 0.624 (на 20 val-парах, beam=4)

### L1 full-FT NLLB-600M (1ep, bs16, lr0.0001)
- best val BLEU = 1.146 (на 8 val-парах, beam=4)

### L1 full-FT NLLB-600M (3ep, bs16, lr0.0001)
- best val BLEU = 7.094 (на 500 val-парах, beam=4)

### L1 full-FT NLLB-600M (3ep, bs16, lr0.0001)
- best val BLEU = 8.887 (на 500 val-парах, beam=4)

### MADLAD-400-3b zero-shot
- val BLEU = 0.022 (50 пар, beam=4)

### L1 full-FT NLLB-600M (1ep, bs16, lr0.0001)
- best val BLEU = 0.230 (на 50 val-парах, beam=4)

### L1 full-FT NLLB-600M (3ep, bs16, lr0.0001)
- best val BLEU = 6.377 (на 500 val-парах, beam=4)

### L1 full-FT NLLB-600M (1ep, bs16, lr0.0001)
- best val BLEU = 0.147 (на 50 val-парах, beam=4)

### L1 full-FT NLLB-600M (3ep, bs16, lr0.0001)
- best val BLEU = 18.054 (на 500 val-парах, beam=4)
