set shell := ["nu", "-c"]

# Quantization Documentation
# -------------------------
# Available quantization targets:
#   quantize-dynamic    - Apply dynamic quantization (weights only)
#   quantize-static     - Apply static quantization (weights + activations)
#   quantize-compare    - Compare dynamic vs static quantization
#   quantize-advanced   - Test advanced quantization configurations
#   quantize-summary    - Generate comprehensive quantization summary
#   quantize-all       - Run all quantization methods and generate summary

train:
    @uv run src/main.py train

retrain:
    @uv run src/main.py retrain

inference:
    @uv run src/main.py inference

evaluate:
    @uv run src/main.py evaluate

quantize-dynamic:
    # Apply dynamic quantization (weights only, activations remain FP32)
    @uv run src/quantize.py

quantize-static:
    # Apply static quantization with calibration (weights + activations to INT8)
    @uv run src/quantize_static.py

quantize-compare:
    # Compare dynamic vs static quantization performance
    @uv run src/quantize_compare.py

quantize-advanced:
    # Test advanced quantization configurations and QAT
    @uv run src/quantize_advanced.py

quantize-summary:
    # Generate comprehensive quantization summary report
    @uv run src/quantize_summary.py

quantize-final:
    # Show final deployment summary
    @uv run src/final_summary.py

quantize-all:
    # Run all quantization methods and generate comprehensive summary
    @echo "Running dynamic quantization..."
    @uv run src/quantize.py
    @echo "Running static quantization..."
    @uv run src/quantize_static.py
    @echo "Running comparison analysis..."
    @uv run src/quantize_compare.py
    @echo "Generating final summary..."
    @uv run src/final_summary.py
    @echo "Quantization complete! Check result/ folder for models and summary."

inference_quantized:
    @uv run src/inference_quantized.py

extract_param:
    @uv run src/extract_parameters.py

clean:
    @echo "Cleaning up..."
    @rm -rf result/
