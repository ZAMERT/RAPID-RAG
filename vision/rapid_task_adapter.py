from .scene_map import ResolvedSimulationTask


def build_simulation_rapid_task(resolved: ResolvedSimulationTask) -> str:
    lines = ["Generate ABB RAPID code for this simulation task:"]

    if resolved.missing_info:
        lines.append("- keep the RAPID module valid and add TODO comments for missing site data:")
        for item in resolved.missing_info:
            lines.append(f"  - {item}")

    if resolved.home_target and resolved.pick_target:
        lines.append(f"- move from {resolved.home_target} to {resolved.pick_target}")
    elif resolved.pick_target:
        lines.append(f"- move to {resolved.pick_target}")
    else:
        lines.append(f"- pick the {resolved.object_label}; TODO resolve the pick robtarget")

    if resolved.gripper_signal:
        lines.append(f"- close gripper using digital output {resolved.gripper_signal}")
    else:
        lines.append("- close the gripper; TODO resolve the gripper digital output signal")

    if resolved.place_target:
        lines.append(f"- move to {resolved.place_target}")
    else:
        lines.append(f"- place on/in {resolved.target_location}; TODO resolve the place robtarget")

    if resolved.gripper_signal:
        lines.append(f"- open gripper using digital output {resolved.gripper_signal}")
    else:
        lines.append("- open the gripper; TODO resolve the gripper digital output signal")

    if resolved.home_target:
        lines.append(f"- return to {resolved.home_target}")

    return "\n".join(lines)
