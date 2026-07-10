import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .task_extractor import VisionTask


class SceneMapError(ValueError):
    """Raised when a simulation scene map cannot resolve a task target."""


@dataclass(frozen=True)
class ResolvedSimulationTask:
    object_label: str
    target_location: str
    pick_target: str | None
    place_target: str | None
    home_target: str | None
    gripper_signal: str | None
    missing_info: list[str]

    @property
    def ok(self) -> bool:
        return not self.missing_info and bool(self.pick_target and self.place_target)


class SimulationSceneMap:
    _ATTRIBUTE_WEIGHTS = {
        "shape": 3,
        "color": 2,
        "visual_location": 1,
        "size": 1,
    }

    def __init__(self, data: Mapping[str, Any]):
        self.objects = _expect_mapping(data.get("objects", {}), "objects")
        self.locations = _expect_mapping(data.get("locations", {}), "locations")
        self.home_target = _optional_string(data.get("home_target"), "home_target")
        self.gripper_signal = _optional_string(data.get("gripper_signal"), "gripper_signal")

    @classmethod
    def from_file(cls, path: str | Path) -> "SimulationSceneMap":
        map_path = Path(path)
        with map_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise SceneMapError("Scene map root must be a JSON object.")
        return cls(data)

    def resolve(self, task: VisionTask) -> ResolvedSimulationTask:
        object_label = task.object_label()
        object_entry, object_error = self._resolve_object(task)

        location_entry = self._lookup_entry(self.locations, task.target_location)
        missing_info = list(task.missing_info)

        pick_target = None
        if object_entry is None:
            missing_info.append(object_error or f"No scene-map object entry for '{object_label}'.")
        else:
            pick_target = _optional_string(object_entry.get("pick_target"), f"objects.{object_label}.pick_target")
            if not pick_target:
                missing_info.append(f"No pick_target configured for '{object_label}'.")

        place_target = None
        if location_entry is None:
            missing_info.append(f"No scene-map location entry for '{task.target_location}'.")
        else:
            place_target = _optional_string(
                location_entry.get("place_target"),
                f"locations.{task.target_location}.place_target",
            )
            if not place_target:
                missing_info.append(f"No place_target configured for '{task.target_location}'.")

        if not self.gripper_signal:
            missing_info.append("No gripper_signal configured in scene map.")

        return ResolvedSimulationTask(
            object_label=object_label,
            target_location=task.target_location,
            pick_target=pick_target,
            place_target=place_target,
            home_target=self.home_target,
            gripper_signal=self.gripper_signal,
            missing_info=missing_info,
        )

    def _resolve_object(
        self, task: VisionTask
    ) -> tuple[Mapping[str, Any] | None, str | None]:
        """Resolve an object by semantic fields, while supporting legacy key labels."""
        requested = {
            key: value
            for key, value in task.object_attributes.items()
            if key in {"color", "size", "shape", "visual_location"}
            and isinstance(value, str)
            and value.strip()
        }
        candidates: list[tuple[int, str, Mapping[str, Any]]] = []

        for object_id, value in self.objects.items():
            if not isinstance(value, dict):
                raise SceneMapError(f"Scene map entry '{object_id}' must be an object.")
            descriptor = self._object_descriptor(str(object_id), value)
            if not self._label_matches(descriptor, task):
                continue
            score = sum(
                self._ATTRIBUTE_WEIGHTS[field]
                for field, expected in requested.items()
                if field in descriptor
                and _normalize_label(descriptor[field]) == _normalize_label(str(expected))
            )
            candidates.append((score, str(object_id), value))

        if candidates:
            best_score = max(score for score, _, _ in candidates)
            best = [candidate for candidate in candidates if candidate[0] == best_score]
            if len(best) == 1:
                return best[0][2], None
            ids = ", ".join(object_id for _, object_id, _ in best)
            return None, (
                f"Ambiguous scene-map object '{task.object_label()}': "
                f"best score {best_score}, matches {ids}."
            )
        return None, f"No scene-map object entry matches '{task.object_label()}'."

    @staticmethod
    def _object_descriptor(object_id: str, entry: Mapping[str, Any]) -> dict[str, str]:
        attributes = entry.get("attributes", {})
        if attributes is not None and not isinstance(attributes, dict):
            raise SceneMapError(f"objects.{object_id}.attributes must be an object.")
        descriptor: dict[str, str] = {}
        label = entry.get("label", object_id)
        if isinstance(label, str) and label.strip():
            descriptor["label"] = label.strip()
        for field in ("color", "size", "shape", "visual_location"):
            value = (attributes or {}).get(field, entry.get(field))
            if isinstance(value, str) and value.strip():
                descriptor[field] = value.strip()
        return descriptor

    @staticmethod
    def _label_matches(descriptor: Mapping[str, str], task: VisionTask) -> bool:
        label = _normalize_label(descriptor.get("label", ""))
        noun = _normalize_label(task.object)
        full_label = _normalize_label(task.object_label())
        return label in {noun, full_label}

    @staticmethod
    def _lookup_entry(entries: Mapping[str, Any], label: str) -> Mapping[str, Any] | None:
        normalized_label = _normalize_label(label)
        for key, value in entries.items():
            entry_label = value.get("label") if isinstance(value, dict) else None
            if (
                _normalize_label(str(key)) == normalized_label
                or isinstance(entry_label, str)
                and _normalize_label(entry_label) == normalized_label
            ):
                if not isinstance(value, dict):
                    raise SceneMapError(f"Scene map entry '{key}' must be an object.")
                return value
        return None


def _expect_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise SceneMapError(f"{field_name} must be a JSON object.")
    return value


def _optional_string(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SceneMapError(f"{field_name} must be a non-empty string when provided.")
    return value.strip()


def _normalize_label(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().lower())
