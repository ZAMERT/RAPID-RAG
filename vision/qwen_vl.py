# vision/qwen_vl.py

from pathlib import Path
import importlib.util
import os
from typing import Optional, Union

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


DEFAULT_QWEN_VL_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_QWEN_VL_DEVICE = "cpu"


class QwenVL:
    """
    Minimal wrapper for Qwen2.5-VL.

    Responsibility:
    - load Qwen2.5-VL model
    - accept image + prompt
    - return generated text

    It should NOT contain task-specific prompts or JSON schemas.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_QWEN_VL_MODEL,
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        max_pixels: int = 1280 * 28 * 28,
        attn_implementation: Optional[str] = None,
        debug: bool = False,
        local_files_only: bool = False,
    ):
        self.debug = debug
        self._debug("checking runtime dependencies")
        self._check_runtime_dependencies()
        self.model_name = model_name
        self.device = device or os.getenv("QWEN_VL_DEVICE", DEFAULT_QWEN_VL_DEVICE)
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("QwenVL device must be 'cpu' or 'cuda'.")
        self.torch_dtype = torch_dtype or (
            torch.bfloat16 if self.device == "cuda" else torch.float32
        )

        self._debug(
            f"loading processor model={self.model_name} max_pixels={max_pixels}"
        )
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            max_pixels=max_pixels,
            local_files_only=local_files_only,
        )

        model_kwargs = {
            "torch_dtype": self.torch_dtype,
            "device_map": "auto" if self.device == "cuda" else None,
            "trust_remote_code": True,
            "local_files_only": local_files_only,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation

        self._debug(
            "loading model "
            f"device={self.device} dtype={self.torch_dtype} "
            f"attn_implementation={attn_implementation or 'default'}"
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name,
            **model_kwargs,
        )

        if self.device == "cpu":
            self._debug("moving model to cpu")
            self.model.to("cpu")

        self._debug("setting model eval mode")
        self.model.eval()
        self._debug("model ready")

    def generate(
        self,
        image_path: Union[str, Path],
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 512,
    ) -> str:
        self._debug(f"loading image {image_path}")
        image = self._load_image(image_path)

        self._debug("building chat messages")
        messages = self._build_messages(
            image=image,
            prompt=prompt,
            system_prompt=system_prompt,
        )

        self._debug("applying chat template")
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        self._debug("building processor tensors")
        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        self._debug("running model.generate")
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        self._debug("decoding output")
        generated_ids = [
            output[len(input_ids):]
            for input_ids, output in zip(inputs.input_ids, output_ids)
        ]

        response = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return response.strip()

    def _debug(self, message: str) -> None:
        if self.debug:
            print(f"[QwenVL] {message}", flush=True)

    @staticmethod
    def _load_image(image_path: Union[str, Path]) -> Image.Image:
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        return Image.open(image_path).convert("RGB")

    @staticmethod
    def _check_runtime_dependencies() -> None:
        if importlib.util.find_spec("torchvision") is None:
            raise RuntimeError(
                "Qwen2.5-VL requires torchvision because transformers loads "
                "Qwen2VLVideoProcessor with the processor bundle. Install it in "
                "the same environment used to run generate_rapid_vision.py, for "
                "example: conda activate abb && pip install torchvision"
            )

    @staticmethod
    def _build_messages(
        image: Image.Image,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> list:
        messages = []

        if system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt,
                }
            )

        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        )

        return messages


if __name__ == "__main__":
    vlm = QwenVL()

    result = vlm.generate(
        image_path="experiments/vlm/sample_images/scene1.png",
        prompt="Describe this robot scene briefly.",
        system_prompt="You are a vision-language assistant for robot scene understanding.",
    )

    print(result)
