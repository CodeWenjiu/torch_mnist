set shell := ["nu", "-c"]

train:
    @uv run src/main.py train

retrain:
    @uv run src/main.py retrain

inference:
    @uv run src/main.py inference

evaluate:
    @uv run src/main.py

quantize:
    @uv run src/main.py quantize

inference_quantized:
    @uv run src/inference_quantized.py

extract_param:
    @uv run src/extract_parameters.py
