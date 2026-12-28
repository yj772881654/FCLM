"""Select the model before Transformers registers the shared configuration."""
import os

_stage = os.environ.get("FCLM_STAGE")
if _stage == "1":
    from .language_model.osprey_qwen_stage1 import OspreyConfig, OspreyQwenForCausalLM
elif _stage == "2":
    from .language_model.osprey_qwen_stage2 import OspreyConfig, OspreyQwenForCausalLM
elif _stage is None:
    from .language_model.osprey_qwen import OspreyConfig, OspreyQwenForCausalLM
else:
    raise ValueError("FCLM_STAGE must be 1 or 2")

__all__ = ["OspreyConfig", "OspreyQwenForCausalLM"]
