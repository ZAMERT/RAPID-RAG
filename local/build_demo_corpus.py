#!/usr/bin/env python3
"""
WP2-side helper: generate a SMALL stand-in ABB RAPID corpus in the HTML shape
WP1's parser expects (span.maplabel title; rows of <td><span class="blocklabel">
Section</span></td><td>body</td>; code in div.computerscripts). Content is
concise but CORRECT RAPID reference so retrieval evidence is real and the
validator's evidence-grounding check can pass. This is a demo stand-in for the
real OmniCore 7.10 manuals, NOT the WP1 manual set.

Writes into RAG/rapid_docs/ABB.RobotWareDoc.OmniCore-7.10/Documentation/en/{rapid_manual_html,rapid_kernel,rapid_overview}/.
Does not modify any WP1 source file.
"""
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / Path("rapid_docs/ABB.RobotWareDoc.OmniCore-7.10/"
            "Documentation/en")

# page = (doc_dir, filename, title, [(section, [body_line,...], is_code), ...])
PAGES = [
    ("rapid_manual_html", "MoveJ", "MoveJ - Moves the robot by joint movement", [
        ("Description", ["MoveJ is used to move the robot quickly from one point to another when that movement does not have to be in a straight line."], False),
        ("Syntax", ["MoveJ ToPoint, Speed, Zone, Tool;"], True),
        ("Arguments", ["ToPoint (robtarget) The destination point of the robot and external axes.",
                       "Speed (speeddata) The speed data that applies to movements, for example v100, v200, v1000.",
                       "Zone (zonedata) The zone data, for example fine, z10, z50.",
                       "Tool (tooldata) The tool in use, for example tool0."], False),
        ("Basic examples", ["MoveJ pHome, v1000, fine, tool0;",
                            "MoveJ p1, v1000, z50, tGripper;"], True),
    ]),
    ("rapid_manual_html", "MoveL", "MoveL - Moves the robot linearly", [
        ("Description", ["MoveL is used to move the tool center point (TCP) linearly to a given destination."], False),
        ("Syntax", ["MoveL ToPoint, Speed, Zone, Tool;"], True),
        ("Arguments", ["ToPoint (robtarget) The destination point.",
                       "Speed (speeddata) for example v50, v100, v500.",
                       "Zone (zonedata) for example fine, z10.",
                       "Tool (tooldata) for example tool0 or tGripper."], False),
        ("Basic examples", ["MoveL pPick, v100, fine, tGripper;",
                            "MoveL Offs(pPick, 0, 0, 100), v500, z10, tGripper;"], True),
    ]),
    ("rapid_manual_html", "SetDO", "SetDO - Changes the value of a digital output signal", [
        ("Description", ["SetDO is used to change the value of a digital output signal, with or without a time delay."], False),
        ("Syntax", ["SetDO Signal, Value;"], True),
        ("Arguments", ["Signal (signaldo) The name of the digital output signal to be changed, for example doGripper.",
                       "Value (dionum) The desired value of the signal, 0 or 1."], False),
        ("Basic examples", ["SetDO doGripper, 1;", "SetDO doGripper, 0;"], True),
    ]),
    ("rapid_manual_html", "Reset", "Reset - Resets a digital output signal", [
        ("Description", ["Reset is used to reset the value of a digital output signal to 0."], False),
        ("Syntax", ["Reset Signal;"], True),
        ("Arguments", ["Signal (signaldo) The name of the signal to be reset, for example doGripper."], False),
        ("Basic examples", ["Reset doGripper;"], True),
    ]),
    ("rapid_manual_html", "Set", "Set - Sets a digital output signal", [
        ("Description", ["Set is used to set the value of a digital output signal to 1."], False),
        ("Syntax", ["Set Signal;"], True),
        ("Arguments", ["Signal (signaldo) The name of the signal to be set, for example doGripper."], False),
        ("Basic examples", ["Set doGripper;"], True),
    ]),
    ("rapid_manual_html", "WaitTime", "WaitTime - Waits a given amount of time", [
        ("Description", ["WaitTime is used to wait a given amount of time, for example to let a gripper settle."], False),
        ("Syntax", ["WaitTime Time;"], True),
        ("Arguments", ["Time (num) The time, in seconds, that program execution is to wait."], False),
        ("Basic examples", ["WaitTime 0.3;", "WaitTime 1;"], True),
    ]),
    ("rapid_manual_html", "WaitDI", "WaitDI - Waits until a digital input is set", [
        ("Description", ["WaitDI is used to wait until a digital input signal is set to a given value."], False),
        ("Syntax", ["WaitDI Signal, Value;"], True),
        ("Arguments", ["Signal (signaldi) The digital input signal, for example diReady.",
                       "Value (dionum) The awaited value, 0 or 1."], False),
        ("Basic examples", ["WaitDI diReady, 1;"], True),
    ]),
    ("rapid_manual_html", "AccSet", "AccSet - Reduces the acceleration", [
        ("Description", ["AccSet is used to define the acceleration and deceleration used by the robot, as a percentage of normal values."], False),
        ("Syntax", ["AccSet Acc, Ramp;"], True),
        ("Arguments", ["Acc (num) Acceleration as a percentage of normal, 20 to 100.",
                       "Ramp (num) The rate at which acceleration increases, 10 to 100."], False),
        ("Basic examples", ["AccSet 80, 80;", "AccSet 100, 100;"], True),
    ]),
    ("rapid_manual_html", "VelSet", "VelSet - Changes the programmed velocity", [
        ("Description", ["VelSet is used to increase or decrease the programmed velocity of all subsequent positioning instructions, and to set a maximum velocity."], False),
        ("Syntax", ["VelSet Override, Max;"], True),
        ("Arguments", ["Override (num) Velocity as a percentage of programmed, for example 100.",
                       "Max (num) Maximum velocity in mm/s, for example 2000."], False),
        ("Basic examples", ["VelSet 100, 2000;"], True),
    ]),
    ("rapid_manual_html", "Offs", "Offs - Displaces a robtarget position", [
        ("Description", ["Offs is used to add a displacement, expressed in millimeters, to a robtarget position, in the object coordinate system."], False),
        ("Syntax", ["Offs (Point, XOffset, YOffset, ZOffset)"], True),
        ("Arguments", ["Point (robtarget) The reference position, for example pPick.",
                       "XOffset, YOffset, ZOffset (num) The displacement in mm along the x, y, z axes."], False),
        ("Basic examples", ["MoveL Offs(pPick, 0, 0, 100), v500, z10, tGripper;"], True),
    ]),
    ("rapid_manual_html", "ConfL", "ConfL - Monitors the configuration during linear movement", [
        ("Description", ["ConfL is used to specify whether the robot configuration is monitored during linear movement."], False),
        ("Syntax", ["ConfL Value;"], True),
        ("Arguments", ["Value (switch) \\On or \\Off, controlling configuration control."], False),
        ("Basic examples", ["ConfL \\Off;"], True),
    ]),
    # ---- data types (rapid_kernel) ----
    ("rapid_kernel", "robtarget", "robtarget - Position data", [
        ("Description", ["robtarget (robot target) is used to define the position of the robot and external axes. Position data is normally defined as a CONST or PERS."], False),
        ("Structure", ["A robtarget has components trans (pos), rot (orient), robconf (confdata), extax (extjoint)."], False),
        ("Basic examples", ["CONST robtarget pHome := [[600,0,800],[0,0,1,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];",
                            "CONST robtarget pPick := [[800,200,400],[0,0,1,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];"], True),
    ]),
    ("rapid_kernel", "tooldata", "tooldata - Tool data", [
        ("Description", ["tooldata is used to describe the characteristics of a tool, such as a gripper or a welding gun, including the tool center point (TCP) and load."], False),
        ("Structure", ["A tooldata has components robhold (bool), tframe (pose), tload (loaddata)."], False),
        ("Basic examples", ["PERS tooldata tGripper := [TRUE, [[0,0,120],[1,0,0,0]], [1.5,[0,0,60],[1,0,0,0],0,0,0]];"], True),
    ]),
    ("rapid_kernel", "speeddata", "speeddata - Speed data", [
        ("Description", ["speeddata is used to specify the velocity of the TCP, the tool reorientation, and external axes. Predefined values include v100, v200, v500, v1000."], False),
        ("Predefined data", ["v100 (100 mm/s), v200, v500, v1000, v1500. These are installed system data and must not be redeclared."], False),
        ("Basic examples", ["MoveL pPick, v100, fine, tGripper;"], True),
    ]),
    ("rapid_kernel", "zonedata", "zonedata - Zone data", [
        ("Description", ["zonedata is used to specify how a position is to be terminated, that is, how close to the programmed position the axes must be. fine means the robot stops exactly at the point."], False),
        ("Predefined data", ["fine (stop point), z0, z1, z10, z50, z100. These are installed system data."], False),
        ("Basic examples", ["MoveJ pHome, v1000, fine, tool0;", "MoveL p1, v500, z10, tGripper;"], True),
    ]),
    ("rapid_kernel", "signaldo", "signaldo - Digital output signal", [
        ("Description", ["signaldo is used for digital output signals. The signal is defined in the I/O configuration of the controller and should NOT be declared in the module. Reference it by name, for example doGripper."], False),
        ("Usage", ["Use SetDO, Set, or Reset to change a signaldo. Do not declare doGripper in the module; it is a controller I/O configuration reference."], False),
        ("Basic examples", ["SetDO doGripper, 1;", "Reset doGripper;"], True),
    ]),
    # ---- overview (rapid_overview) ----
    ("rapid_overview", "module_structure", "Module and procedure structure", [
        ("Programming principles", ["A RAPID program is organized into modules. A module begins with MODULE name and ends with ENDMODULE. Executable code is placed in procedures declared with PROC name() and ended with ENDPROC. The entry procedure is normally PROC main()."], False),
        ("Basic examples", ["MODULE PickPlace",
                            "  PROC main()",
                            "    MoveJ pHome, v1000, fine, tGripper;",
                            "  ENDPROC",
                            "ENDMODULE"], True),
    ]),
    ("rapid_overview", "motion_principles", "Motion principles", [
        ("Programming principles", ["Use MoveJ for fast point-to-point motion where the path is not critical, and MoveL for linear motion where the TCP must follow a straight line. Approach and retract are commonly done with Offs to displace a robtarget along z. Use fine at grasp/release points and zone data such as z10 at via points."], False),
        ("Basic examples", ["MoveL Offs(pPick, 0, 0, 100), v500, z10, tGripper;",
                            "MoveL pPick, v100, fine, tGripper;",
                            "SetDO doGripper, 1;",
                            "WaitTime 0.3;"], True),
    ]),
]


def esc(s):
    return html.escape(s)


def render(title, sections):
    rows = []
    for section, lines, is_code in sections:
        if is_code:
            body = ('<div class="computerscripts">'
                    + "".join(f"<p>{esc(l)}</p>" for l in lines) + "</div>")
        else:
            body = "".join(f"<p>{esc(l)}</p>" for l in lines)
        rows.append(f'<tr><td><span class="blocklabel">{esc(section)}</span></td>'
                    f'<td>{body}</td></tr>')
    return (f"<html><head><title>{esc(title)}</title></head><body>"
            f'<span class="maplabel">{esc(title)}</span>'
            f"<table>{''.join(rows)}</table></body></html>")


def main():
    n = 0
    for doc_dir, fname, title, sections in PAGES:
        d = ROOT / doc_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{fname}.html").write_text(render(title, sections), encoding="utf-8")
        n += 1
    print(f"Wrote {n} stub HTML pages under {ROOT}")
    for doc_dir in ("rapid_manual_html", "rapid_kernel", "rapid_overview"):
        cnt = len(list((ROOT / doc_dir).glob("*.html")))
        print(f"  {doc_dir}: {cnt} pages")


if __name__ == "__main__":
    main()
