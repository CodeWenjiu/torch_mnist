set shell := ["nu", "-c"]

train:
    @uv run src/main.py train

inference:
    @uv run src/main.py inference

evaluate:
    @uv run src/main.py evaluate

retrain:
    @uv run src/main.py retrain
