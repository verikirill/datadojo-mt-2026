# Fine-tuned ByT5-base Ru->Ab solution for Yandex contest task B.
# Base: Yandex internal registry pytorch (recommended; guaranteed on their L4,
# torch 2.8+cu126 -> sm_89 kernels). ByT5 is byte-level so it spells Abkhaz
# losslessly; full bf16 weights in ./weights load OFFLINE (no quantization).
FROM cr.yandex/crp2q2b12lka2f8enigt/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

# ByT5 needs only transformers (byte-level tokenizer -> NO sentencepiece/protobuf,
# full bf16 -> NO bitsandbytes).
RUN pip3 install --no-cache-dir \
    "transformers==5.9.0" \
    "accelerate>=1.0.0"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_XET=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /workspace
COPY . .

ENTRYPOINT ["python3", "solution.py"]
