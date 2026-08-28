# A / ЧЕМПИОН 27.6: gemma-4-E2B (fp16) + transformers 5.5.0.
# База — образ Яндекса (как в проверяющей системе); pytorch уже внутри.
FROM cr.yandex/crp2q2b12lka2f8enigt/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

RUN apt-get update && apt-get install -y build-essential

RUN pip3 install --no-cache-dir \
    "accelerate" \
    "transformers==5.5.0"

WORKDIR /workspace
COPY . .

ENTRYPOINT ["python3", "solution.py"]
