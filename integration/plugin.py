"""vLLM general plugin entry point, loaded in the engine and its workers."""
import logging
import os
from importlib.metadata import version

VLLM_VERSION = "0.11.2"
BACKEND_PATH = "integration.vllm_backend.PagedDecodeBackend"


def require_vllm_version():
    actual = version("vllm")
    if actual != VLLM_VERSION:
        raise RuntimeError(f"This adapter targets vLLM {VLLM_VERSION}, found {actual}")


def register():
    if os.getenv("VLLM_ATTENTION_BACKEND") != "CUSTOM":
        return
    require_vllm_version()
    from vllm.attention.backends.registry import AttentionBackendEnum, register_backend

    custom = AttentionBackendEnum.CUSTOM
    if custom.is_overridden() and custom.get_path() != BACKEND_PATH:
        raise RuntimeError("Another plugin already owns the vLLM CUSTOM backend")
    register_backend(custom, class_path=BACKEND_PATH)
    logging.getLogger(__name__).info("Registered %s", BACKEND_PATH)
