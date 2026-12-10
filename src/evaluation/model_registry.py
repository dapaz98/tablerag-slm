"""
Model metadata used to turn "model" from a label into a MEASURED variable.

The reviewer's core objection is that the paper compares models that differ
along several uncontrolled axes at once. This registry makes those axes
explicit so they can be entered into the analysis (or held constant).

Note the two confounds this table exposes in the original benchmark:

1. `deepseek-coder:6.7b` is served at Q4_0 while every other local model is
   Q4_K_M. Quantisation therefore already varied ACROSS models, uncontrolled.
2. The Together AI models are not served under the local quantisation regime
   at all, so "local vs remote" confounds model, precision and hardware.
"""

MODEL_REGISTRY = {
    "llama3.2:3b": {
        "family": "llama-3.2",
        "params_total_b": 3.2,
        "params_active_b": 3.2,
        "quantization": "Q4_K_M",
        "bits_per_weight": 4.5,
        "serving": "local",
        "backend": "ollama",
    },
    "deepseek-coder:6.7b": {
        "family": "deepseek-coder",
        "params_total_b": 7.0,
        "params_active_b": 7.0,
        # NOT the same quantisation as the others — uncontrolled confound.
        "quantization": "Q4_0",
        "bits_per_weight": 4.5,
        "serving": "local",
        "backend": "ollama",
    },
    "qwen2.5-coder:7b": {
        "family": "qwen2.5-coder",
        "params_total_b": 7.6,
        "params_active_b": 7.6,
        "quantization": "Q4_K_M",
        "bits_per_weight": 4.5,
        "serving": "local",
        "backend": "ollama",
    },
    "gemma4:e4b": {
        "family": "gemma4",
        "params_total_b": 8.0,
        # "e4b" = effective 4B: nested/elastic parameters, only part of the
        # network is active per token.
        "params_active_b": 4.0,
        "quantization": "Q4_K_M",
        "bits_per_weight": 4.5,
        "serving": "local",
        "backend": "ollama",
    },
    "gpt-oss-120b": {
        "family": "gpt-oss",
        "params_total_b": 120.0,
        # Mixture-of-experts: ~5.1B parameters active per token.
        "params_active_b": 5.1,
        "quantization": "provider-managed",
        "bits_per_weight": None,
        "serving": "remote",
        "backend": "together",
    },
    "llama-3.3-70b": {
        "family": "llama-3.3",
        "params_total_b": 70.0,
        "params_active_b": 70.0,
        "quantization": "provider-managed",
        "bits_per_weight": None,
        "serving": "remote",
        "backend": "together",
    },
}


def as_dataframe():
    import pandas as pd

    frame = pd.DataFrame(MODEL_REGISTRY).T
    frame.index.name = "model_name"
    return frame.reset_index()
