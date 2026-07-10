import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol


TASK_SYSTEM_PROMPT = """
You are a vision-language assistant for robot simulation scene understanding.
Extract only the task-relevant object and target location from the image and
the user's instruction. Do not generate robot code or robot coordinates.
Return strict JSON only.
""".strip()


TASK_USER_PROMPT_TEMPLATE = """
User instruction:
{instruction}

Return a JSON object with exactly these fields:
- action: string, such as "place", "pick", or "move"
- object: string noun, such as "ball" or "cube"
- object_attributes: object with visual attributes. Use these keys when visible:
  color, size, shape, visual_location
- target_location: string, such as "table", "box", or "tray"
- confidence: number from 0 to 1
- missing_info: array of strings for ambiguity or missing visual evidence

Rules:
- Use concise English labels that can match a simulation scene map.
- Infer object attributes from the image, not merely from the instruction.
- visual_location should be a concise image-relative value such as
  "lower-left", "center", or "upper-right".
- If the instruction or image is ambiguous, fill missing_info instead of guessing.
- Do not include Markdown fences, explanations, RAPID code, or coordinates.
""".strip()


class TaskExtractionError(ValueError):
    """Raised when the VLM response cannot be parsed as a valid task JSON."""


class VLMClient(Protocol):
    def generate(
        self,
        image_path: str | Path,
        prompt: str,
        system_prompt: str | None = None,
        max_new_tokens: int = 512,
    ) -> str:
        ...


@dataclass(frozen=True)
class VisionTask:
    action: str
    object: str
    object_attributes: dict[str, Any] = field(default_factory=dict)
    target_location: str = ""
    confidence: float = 0.0
    missing_info: list[str] = field(default_factory=list)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "VisionTask":
        required = [
            "action",
            "object",
            "object_attributes",
            "target_location",
            "confidence",
            "missing_info",
        ]
        missing = [key for key in required if key not in data]
        if missing:
            raise TaskExtractionError(f"Missing required VLM task fields: {', '.join(missing)}")

        action = _expect_string(data["action"], "action")
        object_name = _expect_string(data["object"], "object")
        target_location = _expect_string(data["target_location"], "target_location")
        attributes = data["object_attributes"]
        missing_info = data["missing_info"]
        confidence = data["confidence"]

        if not isinstance(attributes, dict):
            raise TaskExtractionError("object_attributes must be a JSON object.")
        if not isinstance(missing_info, list) or not all(isinstance(item, str) for item in missing_info):
            raise TaskExtractionError("missing_info must be an array of strings.")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            raise TaskExtractionError("confidence must be a number from 0 to 1.")
        if confidence < 0 or confidence > 1:
            raise TaskExtractionError("confidence must be between 0 and 1.")

        return cls(
            action=action,
            object=object_name,
            object_attributes=dict(attributes),
            target_location=target_location,
            confidence=float(confidence),
            missing_info=list(missing_info),
        )

    def object_label(self) -> str:
        parts = []
        color = self.object_attributes.get("color")
        if isinstance(color, str) and color.strip():
            parts.append(color.strip())
        parts.append(self.object.strip())
        return " ".join(parts)


class VisionTaskExtractor:
    def __init__(
        self,
        vlm: VLMClient | None = None,
        model_name: str | None = None,
        device: str | None = None,
        max_pixels: int = 1280 * 28 * 28,
        attn_implementation: str | None = None,
        debug: bool = False,
        local_files_only: bool = False,
    ):
        if vlm is None:
            from .qwen_vl import DEFAULT_QWEN_VL_MODEL, QwenVL

            vlm = QwenVL(
                model_name=model_name or DEFAULT_QWEN_VL_MODEL,
                device=device,
                max_pixels=max_pixels,
                attn_implementation=attn_implementation,
                debug=debug,
                local_files_only=local_files_only,
            )
        self.vlm = vlm

    def extract(self, image_path: str | Path, instruction: str) -> VisionTask:
        response = self.vlm.generate(
            image_path=image_path,
            prompt=TASK_USER_PROMPT_TEMPLATE.format(instruction=instruction.strip()),
            system_prompt=TASK_SYSTEM_PROMPT,
            max_new_tokens=512,
        )
        return parse_vision_task(response)


def parse_vision_task(response: str) -> VisionTask:
    data = json.loads(_extract_json_text(response))
    if not isinstance(data, dict):
        raise TaskExtractionError("VLM response must be a JSON object.")
    return VisionTask.from_mapping(data)


def _extract_json_text(response: str) -> str:
    text = response.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _expect_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TaskExtractionError(f"{field_name} must be a non-empty string.")
    return value.strip()
