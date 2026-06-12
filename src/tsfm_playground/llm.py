"""Optional local LLM description generation for usecase outputs."""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import LlmSettings, Settings
from .schemas import UsecaseResponse

_KRW_AMOUNT_RE = re.compile(r"(?P<amount>\d{1,3}(?:,\d{3})+|\d+)\s*원")
_EXPECTED_BILL_RE = re.compile(
    r"(?P<prefix>(?:월말\s*)?(?:예상|예측)\s*(?:전기)?요금[^0-9]{0,24})"
    r"(?P<amount>\d{1,3}(?:,\d{3})+|\d+)\s*원"
)
_ISO_TIMESTAMP_RE = re.compile(
    r"\b(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})T"
    r"(?P<hour>\d{2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?"
    r"(?:Z|[+-]\d{2}:\d{2})?\b"
)
_AWKWARD_TEMPERATURE_CAUSE_PATTERNS = [
    re.compile(
        r"입력\s*이벤트\s*'[^']+'\s*와\s*온도\s*변화의\s*시간\s*관계가\s*"
        r"확인될\s*수\s*있으나,\s*원인\s*후보는\s*확정되지\s*않습니다\.?"
    ),
    re.compile(
        r"입력\s*이벤트\s*'[^']+'\s*이후\s*온도\s*변화가\s*이어져\s*환기\s*영향\s*"
        r"가능성을\s*확인할\s*수\s*있는\s*참고\s*가능한\s*원인\s*후보가\s*"
        r"제시됩니다\.?"
    ),
]
_REVISION_SHA_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
logger = logging.getLogger(__name__)


class LlmLoadError(RuntimeError):
    """Raised when an enabled LLM provider cannot be loaded."""


class TextGenerator(Protocol):
    provider: str
    source_ref: str | None

    def load(self, cfg: LlmSettings) -> None:
        raise NotImplementedError

    def generate(self, prompt: dict[str, Any]) -> str:
        raise NotImplementedError

    def generate_stream(self, prompt: dict[str, Any]) -> Iterator[str]:
        yield self.generate(prompt)

    def info_extra(self) -> dict[str, Any]:
        return {}


@dataclass
class LlmResult:
    status: str
    provider: str
    model_id: str | None
    text: str | None = None
    error: str | None = None
    extra: dict[str, Any] | None = None

    def to_raw(self) -> dict[str, Any]:
        raw: dict[str, Any] = {
            "status": self.status,
            "provider": self.provider,
            "model_id": self.model_id,
        }
        if self.text:
            raw["text"] = self.text
        if self.error:
            raw["error"] = self.error
        if self.extra:
            raw["extra"] = self.extra
        return raw


def _source_ref(cfg: LlmSettings) -> str | None:
    return cfg.model_path or cfg.model_id


def _looks_remote_source(source: str | None) -> bool:
    if not source:
        return False
    expanded = Path(source).expanduser()
    if expanded.exists():
        return False
    if source.startswith(("/", "./", "../", "~")):
        return False
    return "/" in source or source.startswith("hf://")


def _guard_remote_source(cfg: LlmSettings) -> None:
    source = _source_ref(cfg)
    if _looks_remote_source(source) and not cfg.allow_remote_download:
        raise LlmLoadError(
            f"LLM source {source!r} looks remote. Set llm.allow_remote_download=true "
            "to permit provider-initiated downloads."
        )


def _is_pinned_revision(revision: Any) -> bool:
    return isinstance(revision, str) and bool(_REVISION_SHA_RE.fullmatch(revision))


def _prompt_text(prompt: dict[str, Any]) -> str:
    user = prompt.get("user", {})
    instruction = user.get("instruction", "")
    facts = user.get("facts", {})
    output_contract = user.get("output_contract", {})
    must_include = output_contract.get("must_include", [])
    must_not_include = output_contract.get("must_not_include", [])
    fact_guidance = facts.get("writing_guidance", {}) if isinstance(facts, dict) else {}
    style_bans = fact_guidance.get("avoid", []) if isinstance(fact_guidance, dict) else []
    writing_guidance = output_contract.get("writing_guidance")
    writing_guidance_text = (
        "Writing guidance:\n"
        f"{json.dumps(writing_guidance, ensure_ascii=False)}\n\n"
        if writing_guidance
        else ""
    )
    style_bans_text = (
        "Style bans:\n"
        f"{json.dumps(style_bans, ensure_ascii=False)}\n\n"
        if style_bans
        else ""
    )
    return (
        f"{prompt.get('system', '')}\n\n"
        f"Instruction:\n{instruction}\n\n"
        "Write only the final Korean natural-language description. "
        "If facts.narrative_plan exists, use it as the primary writing order. "
        "Do not return JSON, Markdown, code fences, field names, or a copy of the contract.\n\n"
        f"{writing_guidance_text}"
        f"{style_bans_text}"
        "Facts to preserve, not copy verbatim:\n"
        f"{json.dumps(must_include, ensure_ascii=False)}\n\n"
        "Forbidden content:\n"
        f"{json.dumps(must_not_include, ensure_ascii=False)}\n\n"
        "Facts JSON:\n"
        f"{json.dumps(facts, ensure_ascii=False, indent=2)}"
    ).strip()


class FakeTextGenerator:
    provider = "fake"
    source_ref = "fake://llm-template"

    def load(self, _cfg: LlmSettings) -> None:
        return

    def info_extra(self) -> dict[str, Any]:
        return {"mode": "deterministic-template"}

    def generate(self, prompt: dict[str, Any]) -> str:
        facts = prompt.get("user", {}).get("facts", {})
        if facts.get("scenario") in {
            "temperature_sliding_context_anomaly",
            "temperature_forecast_band_anomaly",
        }:
            return self._generate_temperature_anomaly(facts)
        if facts.get("scenario") in {
            "temperature_segment_playback_event",
            "temperature_realtime_segment_event",
        }:
            return self._generate_temperature_segment_event(facts)
        if facts.get("scenario") == "monthly_power_bill_forecast":
            return self._generate_power_bill(facts)
        if facts.get("scenario") == "home_occupancy_classification":
            return self._generate_occupancy(facts)
        usage = facts.get("monthly_usage_kwh") or facts.get("usage", {})
        tariff = facts.get("progressive_tariff") or facts.get("tariff", {})
        bill = facts.get("estimated_bill_krw") or facts.get("estimated_bill", {})
        observed = usage.get("current_cumulative", usage.get("observed_kwh", 0))
        projected = usage.get("projected_month_total", usage.get("projected_month_kwh", 0))
        tier = tariff.get("active_tier", "unknown")
        estimated = int(round(float(bill.get("total", bill.get("estimated_bill_krw", 0)))))
        return (
            f"현재 누적 사용량은 {observed:.1f}kWh이고 월말 예측 사용량은 "
            f"{projected:.1f}kWh입니다. 적용 누진 구간은 {tier}이며 예상 전기요금은 "
            f"약 {estimated:,}원입니다. 피크 시간대 사용량을 줄이면 다음 구간 진입 "
            "리스크를 낮출 수 있습니다."
        )

    def _generate_power_bill(self, facts: dict[str, Any]) -> str:
        exact = facts.get("exact_output_values", {})
        current_date = exact.get("billing_current_date", "")
        current = exact.get("current_cumulative", "현재 누적 사용량")
        projected = exact.get("projected_month_total", "월말 예측 사용량")
        tier = exact.get("active_tier", "누진 구간")
        estimated = exact.get("estimated_bill", "예상 전기요금")
        risk_message = exact.get("risk_message", "")
        savings_tip = exact.get("savings_tip") or facts.get("savings_recommendation", {}).get(
            "tip",
            risk_message,
        )
        usage_subject = (
            f"{current_date} 누적 전력 사용량"
            if current_date
            else "현재 누적 전력 사용량"
        )
        return (
            f"{usage_subject}은 {current}이며 월말 예측 전력 사용량은 {projected}입니다. "
            f"적용 누진 구간은 {tier}이며 예상 전기요금은 {estimated}입니다. "
            f"{savings_tip}"
        ).strip()

    def _generate_temperature_anomaly(self, facts: dict[str, Any]) -> str:
        exact = facts.get("exact_output_values", {})
        time = exact.get("representative_time", "대표 시점")
        observed = exact.get("observed_temperature", "관측 온도")
        band = exact.get("reference_band", "context 기준 범위")
        direction = exact.get("direction", "이탈")
        count = exact.get("anomaly_count", "0개")
        point_count = exact.get("anomaly_point_count", "")
        duration_summary = exact.get("anomaly_duration_summary", "")
        count_text = duration_summary or f"총 {count} 구간"
        if point_count and not duration_summary:
            count_text = f"{count_text}({point_count})"
        basis = exact.get("detection_basis", "context 기준 구간 밖")
        deviation = exact.get("temperature_deviation", "없음")
        detection_sentence = (
            f"{count_text}이 {basis} 기준으로 탐지되었고, "
            f"대표 기준 이탈 온도는 {deviation}입니다."
            if deviation != "없음"
            else f"{count_text}이 {basis} 기준으로 탐지되었습니다."
        )
        cause = exact.get("cause_candidate", "원인 후보")
        primary_context = exact.get("primary_context", "없음")
        occupancy_attention = exact.get("occupancy_attention", "없음")
        safety_escalation = exact.get("safety_escalation", "없음")
        context_text = (
            f" 주요 context는 {primary_context}입니다."
            if primary_context and primary_context != "없음"
            else ""
        )
        attention_text = (
            f" {occupancy_attention}"
            if occupancy_attention and occupancy_attention != "없음"
            else ""
        )
        safety_text = (
            f" {safety_escalation}"
            if (
                safety_escalation
                and safety_escalation != "없음"
                and safety_escalation not in attention_text
            )
            else ""
        )
        return (
            f"{time}에 {observed}가 {band} 밖으로 벗어난 {direction} 이상온도입니다. "
            f"{detection_sentence}{context_text} {cause}{attention_text}{safety_text} "
            "다만 확정 원인으로 단정하지 않습니다."
        )

    def _generate_temperature_segment_event(self, facts: dict[str, Any]) -> str:
        exact = facts.get("exact_output_values", {})
        guidance = facts.get("occupancy_guidance", {})
        if guidance.get("available") is False:
            guidance = {}
        time_range = exact.get("time_range", "해당 구간")
        observed = exact.get("observed_temperature", "관측 온도")
        deviation = exact.get("temperature_deviation", "기준 이탈")
        basis = exact.get("reference_basis", "정상 기준 구간")
        duration = exact.get("duration", "")
        temperature_judgment = exact.get("temperature_judgment_phrase", "")
        severity_judgment = exact.get("severity_judgment_phrase", "")
        safety_escalation = exact.get("safety_escalation", "")
        state_label = guidance.get("state_label")
        presence_phrase = guidance.get("user_presence_phrase", "")
        action_phrase = guidance.get("recommended_action_phrase", "")
        notification_phrase = guidance.get("notification_phrase", "")
        safety_note = (
            safety_escalation
            if safety_escalation and safety_escalation != "없음"
            else ""
        )

        def presence_context(phrase: str, fallback: str) -> str:
            if phrase == "사용자 부재중으로 추정":
                return "사용자 부재중으로 추정되는"
            if phrase == "사용자 재실 가능성이 높음":
                return "사용자 재실 가능성이 높은"
            return phrase or fallback

        def action_sentence(action: str) -> str:
            if not action:
                return ""
            if action.endswith("우선"):
                return f"{action}합니다"
            if action.endswith("확인"):
                return f"{action}을 우선합니다"
            return f"{action}합니다"

        if state_label == "비재실 가능성 높음":
            presence = presence_context(presence_phrase, "비재실 가능성이 높은")
            action = action_sentence(action_phrase)
            if exact.get("phase") == "end":
                notification_text = f" {notification_phrase}이며," if notification_phrase else ""
                note = (
                    f"{presence} 구간에서 이상 온도가 이어져{notification_text} "
                    "이후 실내 상태 기록과 장시간 방치 여부를 확인합니다."
                )
            else:
                if safety_note:
                    action_text = f" {notification_phrase}이며 {action}." if action else ""
                    note = f"{presence} 시점이라 {safety_note}{action_text}"
                else:
                    notification_text = f"{notification_phrase}이며 " if notification_phrase else ""
                    note = f"{presence} 시점이라 {notification_text}{action}."
        elif state_label == "재실 가능성 높음":
            presence = presence_context(presence_phrase, "재실 가능성이 높은")
            action = action_sentence(action_phrase)
            if exact.get("phase") == "end":
                note = (
                    f"{presence} 구간에서 이어진 이상 온도이므로 "
                    "사용자 불편 여부와 조치 이력을 확인합니다."
                )
            else:
                note = safety_note or f"{presence} 시점이므로 {action}."
        else:
            note = safety_note or (
                "재실/부재 정보는 사용자 주의 맥락으로 함께 확인합니다." if guidance else ""
            )
        note_sentence = note.rstrip(".") + "." if note else ""
        judgment = temperature_judgment or f"{basis} 대비 {deviation}입니다."
        if exact.get("phase") == "end":
            duration_text = f" {duration} 동안" if duration else ""
            end_judgment = severity_judgment or f"{basis} 대비 {deviation}이 관측되었습니다."
            return (
                f"{time_range} 사이에{duration_text} {observed} 범위의 "
                "이상 온도 구간 종료 이벤트가 확인되었습니다. "
                f"{end_judgment} {note_sentence}"
            ).strip()
        return (
            f"{time_range} 시점에 이상 시작 이벤트가 발생했습니다. "
            f"{observed} 온도가 {judgment} {note_sentence}"
        ).strip()

    def _generate_occupancy(self, facts: dict[str, Any]) -> str:
        exact = facts.get("exact_output_values", {})
        accuracy = exact.get("accuracy", "")
        return f"[참고] Ground truth와 비교했을 때 재실 판단 정확도는 {accuracy}입니다."

    def generate_stream(self, prompt: dict[str, Any]) -> Iterator[str]:
        words = self.generate(prompt).split(" ")
        for index, word in enumerate(words):
            yield word if index == 0 else f" {word}"


class TransformersTextGenerator:
    provider = "transformers"

    def __init__(self) -> None:
        self.source_ref: str | None = None
        self._cfg: LlmSettings | None = None
        self._processor: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._kind = "image-text-to-text"
        self._device: str | None = None
        self._quantization: str | None = None

    def load(self, cfg: LlmSettings) -> None:
        _guard_remote_source(cfg)
        source = _source_ref(cfg)
        if not source:
            raise LlmLoadError("transformers LLM requires llm.model_path or llm.model_id.")
        options = dict(cfg.llm_options)
        self._kind = str(options.pop("task", "image-text-to-text"))
        model_kwargs = dict(options.pop("model_kwargs", {}))
        self._quantization = _normalize_quantization(options.pop("quantization", None))
        revision = options.pop("revision", model_kwargs.get("revision"))
        trust_remote_code = bool(
            options.pop("trust_remote_code", model_kwargs.pop("trust_remote_code", False))
        )
        if trust_remote_code and _looks_remote_source(source) and not _is_pinned_revision(revision):
            raise LlmLoadError(
                "trust_remote_code for a remote LLM source requires llm_options.revision "
                "to be pinned to a commit SHA, or use a vetted local model_path."
            )
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoModelForImageTextToText,
                AutoProcessor,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise LlmLoadError(
                "transformers LLM requires torch and transformers in the environment."
            ) from exc

        loader_kwargs: dict[str, Any] = {}
        if revision:
            loader_kwargs["revision"] = revision
            model_kwargs["revision"] = revision
        if trust_remote_code:
            loader_kwargs["trust_remote_code"] = True
            model_kwargs["trust_remote_code"] = True
        dtype_name = options.pop("torch_dtype", None)
        if dtype_name:
            model_kwargs["torch_dtype"] = _torch_dtype(torch, str(dtype_name))
        if self._quantization == "8bit":
            model_kwargs["quantization_config"] = _bitsandbytes_quantization_config()
            model_kwargs.setdefault("device_map", "auto")

        if self._kind == "text-generation":
            self._tokenizer = AutoTokenizer.from_pretrained(source, **loader_kwargs)
            self._model = AutoModelForCausalLM.from_pretrained(source, **model_kwargs)
        else:
            self._processor = AutoProcessor.from_pretrained(source, **loader_kwargs)
            self._model = AutoModelForImageTextToText.from_pretrained(source, **model_kwargs)

        quantized_load = _uses_quantized_loader(model_kwargs)
        device = None if quantized_load else _resolve_torch_device(torch, cfg.device)
        if device and not quantized_load:
            self._model.to(device)
        self._device = _model_device_label(self._model, device)
        self.source_ref = source
        self._cfg = cfg

    def info_extra(self) -> dict[str, Any]:
        return {
            "task": self._kind,
            "device": self._device,
            "quantization": self._quantization or "none",
        }

    def generate(self, prompt: dict[str, Any]) -> str:
        if self._model is None or self._cfg is None:
            raise RuntimeError("transformers LLM is not loaded.")
        if self._kind == "text-generation":
            return self._generate_text_only(prompt)
        return self._generate_image_text_to_text(prompt)

    def generate_stream(self, prompt: dict[str, Any]) -> Iterator[str]:
        if self._model is None or self._cfg is None:
            raise RuntimeError("transformers LLM is not loaded.")
        if self._kind == "text-generation":
            yield from self._stream_text_only(prompt)
            return
        yield from self._stream_image_text_to_text(prompt)

    def _generation_kwargs(self) -> dict[str, Any]:
        assert self._cfg is not None
        kwargs: dict[str, Any] = {
            "max_new_tokens": self._cfg.max_new_tokens,
            "do_sample": self._cfg.temperature > 0,
        }
        if self._cfg.temperature > 0:
            kwargs["temperature"] = self._cfg.temperature
            kwargs["top_p"] = self._cfg.top_p
            if self._cfg.top_k is not None:
                kwargs["top_k"] = self._cfg.top_k
        if self._cfg.repetition_penalty != 1.0:
            kwargs["repetition_penalty"] = self._cfg.repetition_penalty
        return kwargs

    def _generate_image_text_to_text(self, prompt: dict[str, Any]) -> str:
        assert self._processor is not None
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": _prompt_text(prompt)}],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)
        outputs = self._model.generate(**inputs, **self._generation_kwargs())
        input_length = inputs["input_ids"].shape[-1]
        return self._processor.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        ).strip()

    def _stream_image_text_to_text(self, prompt: dict[str, Any]) -> Iterator[str]:
        assert self._processor is not None
        tokenizer = getattr(self._processor, "tokenizer", None)
        if tokenizer is None:
            yield self._generate_image_text_to_text(prompt)
            return
        from transformers import TextIteratorStreamer

        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": _prompt_text(prompt)}],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        kwargs = {**inputs, **self._generation_kwargs(), "streamer": streamer}
        yield from self._stream_generate(kwargs, streamer)

    def _generate_text_only(self, prompt: dict[str, Any]) -> str:
        assert self._tokenizer is not None
        messages = [
            {"role": "system", "content": prompt.get("system", "")},
            {"role": "user", "content": _prompt_text(prompt)},
        ]
        text = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
        kwargs = self._generation_kwargs()
        if self._tokenizer.eos_token_id is not None:
            kwargs["pad_token_id"] = self._tokenizer.eos_token_id
        outputs = self._model.generate(**inputs, **kwargs)
        input_length = inputs["input_ids"].shape[-1]
        return self._tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        ).strip()

    def _stream_text_only(self, prompt: dict[str, Any]) -> Iterator[str]:
        assert self._tokenizer is not None
        from transformers import TextIteratorStreamer

        messages = [
            {"role": "system", "content": prompt.get("system", "")},
            {"role": "user", "content": _prompt_text(prompt)},
        ]
        text = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        kwargs = {**inputs, **self._generation_kwargs(), "streamer": streamer}
        if self._tokenizer.eos_token_id is not None:
            kwargs["pad_token_id"] = self._tokenizer.eos_token_id
        yield from self._stream_generate(kwargs, streamer)

    def _stream_generate(self, kwargs: dict[str, Any], streamer: Any) -> Iterator[str]:
        errors: list[BaseException] = []

        def run_generate() -> None:
            try:
                self._model.generate(**kwargs)
            except BaseException as exc:  # pragma: no cover - defensive thread bridge.
                errors.append(exc)
                if hasattr(streamer, "end"):
                    streamer.end()

        thread = threading.Thread(target=run_generate, daemon=True)
        thread.start()
        for chunk in streamer:
            if chunk:
                yield chunk
        thread.join()
        if errors:
            raise errors[0]


def _torch_dtype(torch: Any, name: str) -> Any:
    if name == "auto":
        return "auto"
    aliases = {
        "float16": "float16",
        "fp16": "float16",
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
        "float32": "float32",
        "fp32": "float32",
    }
    attr = aliases.get(name)
    if not attr or not hasattr(torch, attr):
        raise LlmLoadError(f"Unsupported torch_dtype {name!r}.")
    return getattr(torch, attr)


def _normalize_quantization(value: Any) -> str | None:
    if value in (None, False):
        return None
    mode = str(value).strip().lower().replace("_", "-")
    if mode in {"", "none", "off", "false", "no"}:
        return None
    if mode in {"8bit", "8-bit", "int8", "bnb-8bit", "bitsandbytes-8bit"}:
        return "8bit"
    raise LlmLoadError(
        "Unsupported llm_options.quantization. Use '8bit' or omit it / set 'none'."
    )


def _bitsandbytes_quantization_config() -> Any:
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise LlmLoadError(
            "llm_options.quantization='8bit' requires bitsandbytes and accelerate "
            "in the server environment."
        ) from exc
    return BitsAndBytesConfig(load_in_8bit=True)


def _uses_quantized_loader(model_kwargs: dict[str, Any]) -> bool:
    return any(
        key in model_kwargs
        for key in ("quantization_config", "load_in_8bit", "load_in_4bit")
    )


def _model_device_label(model: Any, fallback: str | None = None) -> str:
    if fallback:
        return fallback
    device_map = getattr(model, "hf_device_map", None)
    if device_map:
        return f"device_map={device_map}"
    return str(getattr(model, "device", "cpu"))


def _resolve_torch_device(torch: Any, requested: str | None) -> str | None:
    if not requested:
        return None
    if requested == "auto":
        if _torch_cuda_available(torch):
            return "cuda"
        if _torch_mps_available(torch):
            return "mps"
        return None
    if requested == "cuda" and not _torch_cuda_available(torch):
        raise LlmLoadError("llm.device is 'cuda' but PyTorch CUDA is not available.")
    if requested == "mps" and not _torch_mps_available(torch):
        raise LlmLoadError("llm.device is 'mps' but PyTorch MPS is not available.")
    return requested


def _torch_cuda_available(torch: Any) -> bool:
    cuda = getattr(torch, "cuda", None)
    return bool(cuda is not None and cuda.is_available())


def _torch_mps_available(torch: Any) -> bool:
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    return bool(mps is not None and mps.is_available())


GENERATORS: dict[str, type] = {
    "fake": FakeTextGenerator,
    "transformers": TransformersTextGenerator,
}


class LlmManager:
    def __init__(self, cfg: LlmSettings) -> None:
        self.cfg = cfg
        self._generator: TextGenerator | None = None
        self._load_error: str | None = None
        self._lock = threading.RLock()

    @classmethod
    def from_settings(cls, settings: Settings) -> LlmManager:
        return cls(settings.llm)

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    def load_initial(self) -> None:
        if self.cfg.enabled and self.cfg.preload:
            self.ensure_loaded()

    def ensure_loaded(self) -> TextGenerator:
        if not self.cfg.enabled:
            raise LlmLoadError("LLM is disabled.")
        with self._lock:
            if self._generator is not None:
                return self._generator
            generator_cls = GENERATORS.get(self.cfg.provider)
            if generator_cls is None:
                raise LlmLoadError(f"Unknown LLM provider {self.cfg.provider!r}.")
            try:
                generator: TextGenerator = generator_cls()
                generator.load(self.cfg)
                self._generator = generator
                self._load_error = None
            except Exception as exc:
                self._load_error = str(exc)
                raise
            return self._generator

    def generate(self, prompt: dict[str, Any]) -> LlmResult:
        if not self.cfg.enabled:
            return LlmResult(
                status="disabled",
                provider=self.cfg.provider,
                model_id=_source_ref(self.cfg),
            )
        try:
            # Local model backends, especially MPS, are not reliably reentrant.
            with self._lock:
                generator = self.ensure_loaded()
                text = generator.generate(prompt)
                extra = generator.info_extra()
            if not text:
                raise RuntimeError("LLM returned an empty description.")
            return LlmResult(
                status="generated",
                provider=self.cfg.provider,
                model_id=_source_ref(self.cfg),
                text=text,
                extra=extra,
            )
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("LLM generation fell back: %s", exc, exc_info=True)
            return LlmResult(
                status="fallback",
                provider=self.cfg.provider,
                model_id=_source_ref(self.cfg),
                error=str(exc),
            )

    def stream(self, prompt: dict[str, Any]) -> Iterator[LlmResult]:
        if not self.cfg.enabled:
            yield LlmResult(
                status="disabled",
                provider=self.cfg.provider,
                model_id=_source_ref(self.cfg),
            )
            return
        try:
            chunks: list[str] = []
            with self._lock:
                generator = self.ensure_loaded()
                extra = generator.info_extra()
                for chunk in generator.generate_stream(prompt):
                    if not chunk:
                        continue
                    chunks.append(chunk)
                    yield LlmResult(
                        status="delta",
                        provider=self.cfg.provider,
                        model_id=_source_ref(self.cfg),
                        text=chunk,
                    )
            text = "".join(chunks).strip()
            if not text:
                raise RuntimeError("LLM returned an empty description.")
            yield LlmResult(
                status="generated",
                provider=self.cfg.provider,
                model_id=_source_ref(self.cfg),
                text=text,
                extra=extra,
            )
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("LLM streaming fell back: %s", exc, exc_info=True)
            yield LlmResult(
                status="fallback",
                provider=self.cfg.provider,
                model_id=_source_ref(self.cfg),
                error=str(exc),
            )

    def info(self) -> dict[str, Any]:
        info = {
            "enabled": self.cfg.enabled,
            "provider": self.cfg.provider,
            "model_id": _source_ref(self.cfg),
            "loaded": self._generator is not None,
            "preload": self.cfg.preload,
            "load_error": self._load_error,
        }
        if self._generator is not None:
            info["extra"] = self._generator.info_extra()
        return info


def apply_llm_description(
    response: UsecaseResponse,
    manager: LlmManager,
) -> UsecaseResponse:
    prompt = response.raw.get("llm_prompt")
    if not isinstance(prompt, dict):
        return response
    result = manager.generate(prompt)
    return response_with_llm_result(response, result)


def response_with_llm_result(response: UsecaseResponse, result: LlmResult) -> UsecaseResponse:
    result = _validated_llm_result(response, result)
    raw = dict(response.raw)
    raw["llm"] = result.to_raw()
    updates: dict[str, Any] = {"raw": raw}
    if result.status == "generated" and result.text and not _looks_like_contract_echo(result.text):
        updates["text_description"] = result.text
    return response.model_copy(update=updates)


def _validated_llm_result(response: UsecaseResponse, result: LlmResult) -> LlmResult:
    if response.usecase_id == "occupancy_classification":
        return _validated_occupancy_result(response, result)
    if response.usecase_id == "temperature_anomaly":
        return _validated_temperature_anomaly_result(response, result)
    if (
        response.usecase_id != "power_tax_forecast"
        or result.status != "generated"
        or not result.text
    ):
        return result
    result = _validated_power_bill_result(response, result)
    if result.status != "generated" or not result.text:
        return result
    result = _validated_power_current_date_result(response, result)
    if result.status != "generated" or not result.text:
        return result
    return _validated_power_usage_phrase_result(result)


def _validated_temperature_anomaly_result(
    response: UsecaseResponse,
    result: LlmResult,
) -> LlmResult:
    if result.status != "generated" or not result.text:
        return result
    prompt = response.raw.get("llm_prompt")
    facts = prompt.get("user", {}).get("facts", {}) if isinstance(prompt, dict) else {}
    exact = facts.get("exact_output_values", {}) if isinstance(facts, dict) else {}
    if not isinstance(exact, dict):
        return result
    text, validation = _enforce_temperature_anomaly_text(result.text, exact)
    if validation["status"] == "ok":
        return result
    extra = dict(result.extra or {})
    extra["temperature_validation"] = validation
    extra["temperature_original_text"] = result.text
    return LlmResult(
        status="generated",
        provider=result.provider,
        model_id=result.model_id,
        text=text,
        error=None,
        extra=extra,
    )


def _validated_occupancy_result(response: UsecaseResponse, result: LlmResult) -> LlmResult:
    if result.status != "generated":
        return result
    text, validation = _enforce_occupancy_text(response, result.text or "")
    if validation["status"] == "ok":
        return result
    extra = dict(result.extra or {})
    extra["occupancy_validation"] = validation
    if result.text:
        extra["occupancy_original_text"] = result.text
    return LlmResult(
        status="generated",
        provider=result.provider,
        model_id=result.model_id,
        text=text,
        error=None,
        extra=extra,
    )


def _enforce_occupancy_text(response: UsecaseResponse, text: str) -> tuple[str, dict[str, Any]]:
    prompt = response.raw.get("llm_prompt")
    facts = prompt.get("user", {}).get("facts", {}) if isinstance(prompt, dict) else {}
    exact = facts.get("exact_output_values", {}) if isinstance(facts, dict) else {}
    if not isinstance(exact, dict):
        return text, {"status": "ok", "reason": "no_exact_facts"}

    required = ("accuracy",)
    missing = [field for field in required if not str(exact.get(field, "")).strip()]
    if missing:
        return text, {"status": "ok", "reason": "missing_exact_facts", "missing": missing}

    canonical = f"[참고] Ground truth와 비교했을 때 재실 판단 정확도는 {exact['accuracy']}입니다."
    compact_text = re.sub(r"\s+", "", text or "")
    compact_canonical = re.sub(r"\s+", "", canonical)
    if compact_text == compact_canonical:
        return text, {"status": "ok"}
    return canonical, {"status": "rewritten", "reason": "occupancy_reference_note_contract"}


def _validated_power_bill_result(response: UsecaseResponse, result: LlmResult) -> LlmResult:
    expected_bill = _expected_power_bill_krw(response)
    if expected_bill is None:
        return result
    text, validation = _enforce_expected_bill_text(result.text, expected_bill)
    if validation["status"] == "ok":
        return result
    extra = dict(result.extra or {})
    extra["validation"] = validation
    return LlmResult(
        status="generated" if text else "fallback",
        provider=result.provider,
        model_id=result.model_id,
        text=text,
        error=None if text else "LLM output did not include the calculated bill amount.",
        extra=extra,
    )


def _validated_power_current_date_result(
    response: UsecaseResponse,
    result: LlmResult,
) -> LlmResult:
    expected_date = _expected_power_current_date(response)
    if not expected_date:
        return result
    text, validation = _enforce_power_current_date_text(result.text, expected_date)
    if validation["status"] == "ok":
        return result
    extra = dict(result.extra or {})
    extra["date_validation"] = validation
    return LlmResult(
        status="generated",
        provider=result.provider,
        model_id=result.model_id,
        text=text,
        error=None,
        extra=extra,
    )


def _validated_power_usage_phrase_result(result: LlmResult) -> LlmResult:
    text, validation = _enforce_power_usage_phrase_text(result.text or "")
    if validation["status"] == "ok":
        return result
    extra = dict(result.extra or {})
    extra["usage_phrase_validation"] = validation
    if result.text:
        extra["usage_phrase_original_text"] = result.text
    return LlmResult(
        status="generated",
        provider=result.provider,
        model_id=result.model_id,
        text=text,
        error=None,
        extra=extra,
    )


def _expected_power_bill_krw(response: UsecaseResponse) -> int | None:
    bill = response.raw.get("bill")
    if isinstance(bill, dict):
        value = bill.get("estimated_bill_krw")
        if isinstance(value, int | float):
            return int(value)
    prompt = response.raw.get("llm_prompt")
    if isinstance(prompt, dict):
        facts = prompt.get("user", {}).get("facts", {})
        estimated = facts.get("estimated_bill_krw", {}) if isinstance(facts, dict) else {}
        value = estimated.get("total") if isinstance(estimated, dict) else None
        if isinstance(value, int | float):
            return int(value)
    return None


def _expected_power_current_date(response: UsecaseResponse) -> str | None:
    prompt = response.raw.get("llm_prompt")
    if not isinstance(prompt, dict):
        return None
    facts = prompt.get("user", {}).get("facts", {})
    if not isinstance(facts, dict):
        return None
    exact = facts.get("exact_output_values", {})
    if not isinstance(exact, dict):
        return None
    value = exact.get("billing_current_date")
    return value if isinstance(value, str) and value.strip() else None


def _enforce_expected_bill_text(text: str, expected_bill: int) -> tuple[str | None, dict[str, Any]]:
    expected_compact = f"{expected_bill:,}원"
    compact_text = re.sub(r"\s+", "", text)
    if expected_compact in compact_text or f"{expected_bill}원" in compact_text:
        return text, {"status": "ok", "expected_bill_krw": expected_bill}

    replacement = f"약 {expected_bill:,}원"
    corrected, count = _EXPECTED_BILL_RE.subn(
        lambda match: f"{match.group('prefix')}{replacement}",
        text,
        count=1,
    )
    if count:
        return corrected, {
            "status": "corrected_bill_amount",
            "expected_bill_krw": expected_bill,
        }

    amounts = list(_KRW_AMOUNT_RE.finditer(text))
    if len(amounts) == 1:
        only = amounts[0]
        corrected = f"{text[: only.start()]}{replacement}{text[only.end() :]}"
        return corrected, {
            "status": "corrected_single_krw_amount",
            "expected_bill_krw": expected_bill,
        }

    return None, {
        "status": "rejected_missing_expected_bill",
        "expected_bill_krw": expected_bill,
        "found_krw_amounts": [match.group("amount") for match in amounts],
    }


def _enforce_power_current_date_text(text: str, expected_date: str) -> tuple[str, dict[str, Any]]:
    compact_expected = re.sub(r"\s+", "", expected_date)
    compact_text = re.sub(r"\s+", "", text)
    if compact_expected in compact_text:
        return text, {"status": "ok", "expected_current_date": expected_date}

    match = re.fullmatch(
        r"(?P<year>\d{4})년\s*(?P<month>\d{1,2})월\s*(?P<day>\d{1,2})일\s*현재",
        expected_date,
    )
    if match:
        year = re.escape(match.group("year"))
        month = re.escape(match.group("month"))
        month_level_current = re.compile(
            rf"{year}\s*년\s*{month}\s*월(?:\s*\d{{1,2}}\s*일)?\s*현재"
        )
        corrected, count = month_level_current.subn(expected_date, text, count=1)
        if count:
            return corrected, {
                "status": "corrected_current_date",
                "expected_current_date": expected_date,
            }

    return f"{expected_date} {text}", {
        "status": "prefixed_current_date",
        "expected_current_date": expected_date,
    }


def _enforce_temperature_anomaly_text(
    text: str,
    exact_values: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    fixes: list[str] = []

    def replace_timestamp(match: re.Match[str]) -> str:
        fixes.append("normalized_iso_timestamp")
        return _korean_datetime_from_iso_match(match)

    corrected = _ISO_TIMESTAMP_RE.sub(replace_timestamp, text)
    cause_candidate = str(exact_values.get("cause_candidate") or "").strip()
    if cause_candidate:
        for pattern in _AWKWARD_TEMPERATURE_CAUSE_PATTERNS:
            corrected, count = pattern.subn(cause_candidate, corrected)
            if count:
                fixes.append("normalized_cause_candidate")

    if corrected == text:
        return text, {"status": "ok"}
    return corrected, {
        "status": "normalized_temperature_text",
        "fixes": sorted(set(fixes)),
    }


def _korean_datetime_from_iso_match(match: re.Match[str]) -> str:
    second = int(match.group("second") or "0")
    pieces = [
        f"{match.group('year')}년 {match.group('month')}월 {match.group('day')}일 "
        f"{match.group('hour')}시"
    ]
    minute = int(match.group("minute"))
    if minute:
        pieces.append(f"{match.group('minute')}분")
    if second:
        pieces.append(f"{match.group('second')}초")
    return " ".join(pieces)


def _enforce_power_usage_phrase_text(text: str) -> tuple[str, dict[str, Any]]:
    corrected = re.sub(
        r"(?P<prefix>(?:현재\s*)?누적)\s*kWh\s*(?:는|은)",
        r"\g<prefix> 전력 사용량은",
        text,
        flags=re.IGNORECASE,
    )
    corrected = re.sub(
        r"월말\s*예측\s*kWh\s*(?:는|은)",
        "월말 예측 전력 사용량은",
        corrected,
        flags=re.IGNORECASE,
    )
    if corrected == text:
        return text, {"status": "ok"}
    return corrected, {"status": "normalized_usage_kwh_label"}


def _looks_like_contract_echo(text: str) -> bool:
    stripped = text.strip()
    if stripped.startswith("[참고]"):
        return False
    return (
        stripped.startswith("{")
        or stripped.startswith("[")
        or '"must_include"' in stripped
        or '"output_contract"' in stripped
        or '"language"' in stripped[:120]
    )
