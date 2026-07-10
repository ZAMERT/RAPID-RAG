import argparse
import json
from typing import List, Tuple

from dotenv import load_dotenv

from generate_rapid_hybrid import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_DB_DIR,
    DEFAULT_TOP_K,
    generate_rapid,
)
from rapid_rag.embeddings import DEFAULT_EMBEDDING_MODEL
from rapid_rag.llm import DEFAULT_LLM_MODEL, DEFAULT_REASONING_EFFORT, DEFAULT_THINKING
from rapid_rag.loaders import DEFAULT_DOC_DIRS, DEFAULT_MANUAL_ROOT, discover_manual_dirs
from rapid_rag.reranker import DEFAULT_RERANK_MODEL
from vision.rapid_task_adapter import build_simulation_rapid_task
from vision.scene_map import SimulationSceneMap
from vision.task_extractor import VisionTaskExtractor

load_dotenv()


def parse_args():
    parser = argparse.ArgumentParser(description="Generate ABB RAPID code from an image and instruction")
    parser.add_argument("--image", required=True, help="Simulation scene image path")
    parser.add_argument("--instruction", required=True, help="Natural-language visual task instruction")
    parser.add_argument("--scene-map", required=True, help="JSON scene map for simulation robtarget selection")
    parser.add_argument("--vision-mode", choices=["simulation"], default="simulation")
    parser.add_argument("--vlm-model", default=None, help="Qwen-VL model name or local model path")
    parser.add_argument("--vlm-device", choices=["cuda", "cpu"], default=None, help="Force VLM device; default is cpu to avoid unsafe CUDA probing")
    parser.add_argument("--vlm-max-pixels", type=int, default=1280 * 28 * 28)
    parser.add_argument("--vlm-attn-implementation", default=None, help="Try 'eager' to avoid fused attention crashes")
    parser.add_argument("--vlm-local-files-only", action="store_true", help="Load the VLM only from local cache/path")
    parser.add_argument("--debug-vlm", action="store_true", help="Print Qwen-VL loading/generation stages")
    parser.add_argument("--db-dir", default=DEFAULT_DB_DIR)
    parser.add_argument("--manual-root", default=DEFAULT_MANUAL_ROOT)
    parser.add_argument("--manual-dir", default=None)
    parser.add_argument("--languages", nargs="+", default=["en"])
    parser.add_argument("--doc-dirs", nargs="+", default=list(DEFAULT_DOC_DIRS))
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--language", default="en")
    parser.add_argument("--fallback-language", default="en")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--vector-weight", type=float, default=1.0)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--thinking", choices=["enabled", "disabled"], default=DEFAULT_THINKING)
    parser.add_argument("--reasoning-effort", choices=["high", "max"], default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--max-loop", type=int, default=2)
    parser.add_argument("--show-vision-trace", action="store_true")
    parser.add_argument("--show-trace", action="store_true")
    return parser.parse_args()


def generate_rapid_from_vision(
    image_path: str,
    instruction: str,
    scene_map_path: str,
    db_dir: str = DEFAULT_DB_DIR,
    manuals: list = None,
    language: str = "en",
    fallback_language: str = "en",
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
    rerank_enabled: bool = False,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    llm_model: str = DEFAULT_LLM_MODEL,
    thinking: str = DEFAULT_THINKING,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    max_loop: int = 2,
    extractor: VisionTaskExtractor | None = None,
    vlm_model: str | None = None,
    vlm_device: str | None = None,
    vlm_max_pixels: int = 1280 * 28 * 28,
    vlm_attn_implementation: str | None = None,
    vlm_local_files_only: bool = False,
    debug_vlm: bool = False,
) -> Tuple[str, List[dict], dict]:
    extractor = extractor or VisionTaskExtractor(
        model_name=vlm_model,
        device=vlm_device,
        max_pixels=vlm_max_pixels,
        attn_implementation=vlm_attn_implementation,
        local_files_only=vlm_local_files_only,
        debug=debug_vlm,
    )
    vision_task = extractor.extract(image_path, instruction)
    scene_map = SimulationSceneMap.from_file(scene_map_path)
    resolved = scene_map.resolve(vision_task)
    rapid_task = build_simulation_rapid_task(resolved)

    code, retrieved, trace = generate_rapid(
        user_task=rapid_task,
        db_dir=db_dir,
        manuals=manuals,
        language=language,
        fallback_language=fallback_language,
        top_k=top_k,
        candidate_k=candidate_k,
        embedding_model=embedding_model,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        rerank_enabled=rerank_enabled,
        rerank_model=rerank_model,
        llm_model=llm_model,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        max_loop=max_loop,
    )

    trace["vision"] = {
        "task": {
            "action": vision_task.action,
            "object": vision_task.object,
            "object_attributes": vision_task.object_attributes,
            "target_location": vision_task.target_location,
            "confidence": vision_task.confidence,
            "missing_info": vision_task.missing_info,
        },
        "resolved": {
            "object_label": resolved.object_label,
            "target_location": resolved.target_location,
            "pick_target": resolved.pick_target,
            "place_target": resolved.place_target,
            "home_target": resolved.home_target,
            "gripper_signal": resolved.gripper_signal,
            "missing_info": resolved.missing_info,
        },
        "rapid_task": rapid_task,
    }
    return code, retrieved, trace


def main():
    args = parse_args()
    manuals = discover_manual_dirs(
        manual_root=args.manual_root,
        languages=args.languages,
        doc_dirs=args.doc_dirs,
        manual_dir=args.manual_dir,
    )

    code, retrieved, trace = generate_rapid_from_vision(
        image_path=args.image,
        instruction=args.instruction,
        scene_map_path=args.scene_map,
        db_dir=args.db_dir,
        manuals=manuals,
        language=args.language,
        fallback_language=args.fallback_language,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        embedding_model=args.embedding_model,
        vector_weight=args.vector_weight,
        bm25_weight=args.bm25_weight,
        rerank_enabled=args.rerank,
        rerank_model=args.rerank_model,
        llm_model=args.model,
        thinking=args.thinking,
        reasoning_effort=args.reasoning_effort,
        max_loop=args.max_loop,
        vlm_model=args.vlm_model,
        vlm_device=args.vlm_device,
        vlm_max_pixels=args.vlm_max_pixels,
        vlm_attn_implementation=args.vlm_attn_implementation,
        vlm_local_files_only=args.vlm_local_files_only,
        debug_vlm=args.debug_vlm,
    )

    if args.show_vision_trace:
        print("===== Vision Trace =====")
        print(json.dumps(trace["vision"], indent=2, ensure_ascii=False))
        print()

    print("===== Generated RAPID =====")
    print(code)

    print("\n===== Retrieved Sources =====")
    for index, item in enumerate(retrieved, start=1):
        meta = item.get("metadata") or {}
        seg = meta.get("segment", "-")
        print(
            f"{index}. [{seg}] {meta.get('manual')} | {meta.get('title')} | "
            f"{meta.get('section')} | file={meta.get('file')}"
        )

    if args.show_trace:
        print("\n===== Closed-loop Trace =====")
        print(json.dumps(trace, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
