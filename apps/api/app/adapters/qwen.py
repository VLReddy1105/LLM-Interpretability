from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any
from uuid import UUID

from app.adapters.base import ModelAdapter, ProgressCallback
from app.schemas.trace import ModelMetadata, Provenance, TensorReference, TokenTrace
from app.services.device import select_device
from app.tracing.tensor_store import InMemoryTensorStore, summarize_tensor


class QwenAdapter(ModelAdapter):
    """Qwen2 adapter using runtime configuration and targeted forward hooks."""

    _CAPTURE_SUFFIXES = (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "model.norm",
        "lm_head",
    )

    def __init__(self, model_id: str, tensor_store: InMemoryTensorStore) -> None:
        self.model_id = model_id
        self.tensor_store = tensor_store
        self._config = None
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._device = "cpu"

    @staticmethod
    def _imports():
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Real trace mode requires torch and transformers; install apps/api/requirements.txt") from exc
        return torch, AutoConfig, AutoModelForCausalLM, AutoTokenizer

    def _ensure_config(self):
        if self._config is None:
            _, AutoConfig, _, _ = self._imports()
            self._config = AutoConfig.from_pretrained(self.model_id, trust_remote_code=False)
        return self._config

    def _ensure_tokenizer(self):
        if self._tokenizer is None:
            _, _, _, AutoTokenizer = self._imports()
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        return self._tokenizer

    def _ensure_model(self):
        if self._model is None:
            torch, _, AutoModelForCausalLM, _ = self._imports()
            self._torch = torch
            self._device = select_device(torch)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype="auto",
                attn_implementation="eager",
                trust_remote_code=False,
            ).to(self._device)
            self._model.eval()
        return self._model

    def inspect_metadata(self) -> ModelMetadata:
        config = self._ensure_config()
        heads = int(config.num_attention_heads)
        hidden = int(config.hidden_size)
        return ModelMetadata(
            model_id=self.model_id,
            architecture=(config.architectures or [config.model_type])[0],
            layers=int(config.num_hidden_layers),
            hidden_size=hidden,
            attention_heads=heads,
            kv_heads=int(getattr(config, "num_key_value_heads", heads)),
            head_dimension=int(getattr(config, "head_dim", hidden // heads)),
            intermediate_size=int(config.intermediate_size),
            vocabulary_size=int(config.vocab_size),
            rope_theta=float(getattr(config, "rope_theta", 0)) or None,
            rms_norm_epsilon=float(getattr(config, "rms_norm_eps", 0)) or None,
            attention_implementation="eager",
        )

    def tokenize(self, prompt: str) -> list[TokenTrace]:
        tokenizer = self._ensure_tokenizer()
        token_ids = tokenizer.encode(prompt, add_special_tokens=True)
        special_ids = set(tokenizer.all_special_ids)
        return [
            TokenTrace(
                text=tokenizer.convert_ids_to_tokens(token_id),
                decoded=tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
                token_id=int(token_id),
                position=position,
                special=token_id in special_ids,
            )
            for position, token_id in enumerate(token_ids)
        ]

    def _capture_hook(
        self,
        *,
        run_id: UUID,
        generation_step: int,
        module_name: str,
        references: list[TensorReference],
    ) -> Callable[..., None]:
        layer_match = re.search(r"model\.layers\.(\d+)\.", module_name)
        layer = int(layer_match.group(1)) if layer_match else None

        def capture(_module, _inputs, output) -> None:
            value = output[0] if isinstance(output, tuple) else output
            if not hasattr(value, "detach"):
                return
            cpu_tensor = value.detach().float().cpu()
            references.append(self.tensor_store.put(
                run_id=run_id,
                generation_step=generation_step,
                layer=layer,
                component=module_name,
                name=module_name.rsplit(".", 1)[-1],
                payload=cpu_tensor,
                summary=summarize_tensor(value, Provenance.CAPTURED),
            ))

        return capture

    def trace_next_token(
        self,
        prompt: str,
        run_id: str,
        generation_step: int,
        progress: ProgressCallback,
    ) -> tuple[int, str, list[TensorReference]]:
        model = self._ensure_model()
        tokenizer = self._ensure_tokenizer()
        torch = self._torch
        run_uuid = UUID(run_id)
        references: list[TensorReference] = []
        hooks = []

        for module_name, module in model.named_modules():
            if module_name.endswith(self._CAPTURE_SUFFIXES):
                hooks.append(module.register_forward_hook(self._capture_hook(
                    run_id=run_uuid,
                    generation_step=generation_step,
                    module_name=module_name,
                    references=references,
                )))
        try:
            progress("embedding.completed", {"generation_step": generation_step})
            encoded = tokenizer(prompt, return_tensors="pt").to(self._device)
            with torch.inference_mode():
                outputs = model(
                    **encoded,
                    output_attentions=True,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
            for layer, attention in enumerate(outputs.attentions or ()):
                value = attention.detach().float().cpu()
                references.append(self.tensor_store.put(
                    run_id=run_uuid,
                    generation_step=generation_step,
                    layer=layer,
                    component="self_attn",
                    name="attention_probabilities",
                    payload=value,
                    summary=summarize_tensor(attention, Provenance.CAPTURED),
                ))
                progress("layer.completed", {"layer": layer, "generation_step": generation_step})

            logits = outputs.logits[:, -1, :]
            references.append(self.tensor_store.put(
                run_id=run_uuid,
                generation_step=generation_step,
                component="lm_head",
                name="next_token_logits",
                payload=logits.detach().float().cpu(),
                summary=summarize_tensor(logits, Provenance.CAPTURED),
            ))
            token_id = int(torch.argmax(logits, dim=-1).item())
            token = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
            progress("logits.completed", {"generation_step": generation_step})
            return token_id, token, references
        finally:
            for hook in hooks:
                hook.remove()
