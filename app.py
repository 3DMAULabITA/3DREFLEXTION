# =============================================================================
# app.py — NLP Query Computation v.0.6 beta - Loop Optimisation
#
# Architecture: 4-layer pipeline
#   Language Layer    : LLM intent parsing (Ollama, local)
#   Knowledge Layer   : workflow registry (YAML ontology — ICAR/17 domain)
#   Optimization Layer: iterative LLM parameter optimization (Reflexion pattern)
#   Norm Layer        : normative evaluation (UNI 11182 / GeRMA / USIBD LOA)
#
# LAUNCH (Spyder):
#   1. Set working directory to the project folder
#   2. Press F5 — interface available at http://localhost:7861
# =============================================================================

import os
import sys
import copy
import yaml
import logging
from datetime import datetime
from pathlib import Path

import gradio as gr
import plotly.graph_objects as go

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from intent_parser        import parse_intent
from cli_builder          import build_command
from executor             import execute_command, save_execution_log, rename_output_files, keep_largest_file
from result_evaluator     import evaluate_result
from report_generator     import generate_report, SessionEntry
from parameter_optimizer  import optimize_parameters, load_proxy_config
from ransac_cylinder      import fit_cylinders_ransac, RANSAC_AVAILABLE
from ransac_vault         import fit_vaults_ransac,    RANSAC_VAULT_AVAILABLE

# =============================================================================
# Logging
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("app.log", encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)

# =============================================================================
# Config + global session state
# =============================================================================

def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

CONFIG  = load_config()
SESSION = []   # list of SessionEntry

# =============================================================================
# Workflow catalog
# =============================================================================

WORKFLOW_CATALOG = {
    "Pre-processing": {
        "color": "#4A90D9",
        "workflows": [
            ("WF-05", "Subsampling"),
            ("WF-06", "SOR Outlier Filter"),
            ("WF-07", "ICP Alignment"),
        ]
    },
    "Geometric Analysis": {
        "color": "#E8A838",
        "workflows": [
            ("WF-08", "Roughness"),
            ("WF-09", "Curvature"),
            ("WF-10", "Multiscale Features"),
            ("WF-04", "Vertical Planes"),
            ("WF-12", "Horizontal Planes"),
            ("WF-16", "Columns"),
            ("WF-17", "Vaults / Domes"),
        ]
    },
    "Temporal Analysis": {
        "color": "#D94A4A",
        "workflows": [("WF-01", "C2C Comparison")]
    },
    "BIM Interoperability": {
        "color": "#5CB85C",
        "workflows": [("WF-11", "Scan-to-BIM C2M")]
    },
    "Documentation": {
        "color": "#9B59B6",
        "workflows": [
            ("WF-02", "Section Extraction"),
            ("WF-03", "Density QC"),
            ("WF-13", "2.5D Rasterisation"),
        ]
    },
    "Advanced Analysis": {
        "color": "#1ABC9C",
        "workflows": [
            ("WF-14", "Geometric Moments"),
            ("WF-15", "Normals HSV"),
        ]
    },
}

NON_OPTIMIZABLE = {"WF-02", "WF-11", "WF-13", "WF-14", "WF-15", "WF-17"}

STATUS_EMOJI = {
    "compliant":      "✅",
    "warning":        "⚠️",
    "non_compliant":  "❌",
    "not_applicable": "ℹ️",
}

PROXY_STATUS_COLOR = {
    "target":   "#27AE60",
    "too_low":  "#E8A838",
    "too_high": "#D94A4A",
    "unknown":  "#7F8C8D",
}

PROXY_STATUS_LABEL = {
    "target":   "On target",
    "too_low":  "Below target",
    "too_high": "Above target",
    "unknown":  "Unavailable",
}

# =============================================================================
# Helpers
# =============================================================================

def get_workflow_name(workflow_id: str) -> str:
    try:
        with open("registry.yaml", "r", encoding="utf-8") as f:
            reg = yaml.safe_load(f)
        return next((w["name"] for w in reg["workflows"]
                     if w["id"] == workflow_id), workflow_id)
    except Exception:
        return workflow_id


def extract_semantic_tag(user_prompt: str) -> str:
    """Extracts a short keyword from the prompt for semantic file naming."""
    stop = {"a", "an", "the", "from", "of", "with", "and", "or", "for",
            "to", "in", "on", "at", "by", "is", "are", "da", "di", "con",
            "il", "la", "le", "lo", "i", "gli", "un", "una", "per", "su",
            "al", "del", "delle", "della", "dei", "degli"}
    tokens = [t.strip(".,;:()") for t in user_prompt.lower().split()]
    meaningful = [t for t in tokens if t and t not in stop and len(t) > 2]
    return "_".join(meaningful[:3]) if meaningful else "output"


def _has_file_path(text: str) -> bool:
    """Returns True if the text already contains what looks like a file path."""
    import re
    return bool(re.search(r'[A-Za-z]:[/\\]|/[a-zA-Z]|\.\w{2,4}\b', text))


# =============================================================================
# Native file / folder pickers (tkinter — runs on the local server machine)
# =============================================================================

def pick_point_cloud() -> str:
    """Opens a native OS file dialog to select a point cloud file."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        path = filedialog.askopenfilename(
            title="Select point cloud file",
            filetypes=[
                ("Point cloud files", "*.las *.laz *.e57 *.ply *.pcd *.xyz *.pts"),
                ("All files", "*.*"),
            ]
        )
        root.destroy()
        return path if path else ""
    except Exception as e:
        logger.warning(f"File picker error: {e}")
        return ""


def pick_output_folder() -> str:
    """Opens a native OS folder dialog to select the output directory."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        folder = filedialog.askdirectory(
            title="Select output folder",
            initialdir=CONFIG["cloudcompare"]["output_dir"]
        )
        root.destroy()
        return folder if folder else ""
    except Exception as e:
        logger.warning(f"Folder picker error: {e}")
        return ""


# =============================================================================
# Reasoning graph
# =============================================================================

def build_reasoning_graph(opt_result) -> go.Figure:
    """
    Renders the semantic reasoning chain of the LLM optimisation loop.
    Each node = one iteration; colour = proxy metric status.
    """
    fig = go.Figure()

    if not opt_result or not opt_result.optimizable:
        reason = getattr(opt_result, "skip_reason", "") if opt_result else ""
        fig.add_annotation(x=0.5, y=0.5,
            text=f"Optimisation not applied.<br>{reason}",
            xref="paper", yref="paper", showarrow=False,
            font=dict(color="#777", size=12), align="center")
        fig.update_layout(height=140, margin=dict(l=20, r=20, t=20, b=10),
            paper_bgcolor="#FAFAFA", plot_bgcolor="#FAFAFA",
            xaxis=dict(visible=False), yaxis=dict(visible=False))
        return fig

    steps = opt_result.steps
    if not steps:
        fig.add_annotation(x=0.5, y=0.5, text="No iterations recorded.",
            xref="paper", yref="paper", showarrow=False,
            font=dict(color="#777", size=12))
        fig.update_layout(height=140, margin=dict(l=20, r=20, t=20, b=10),
            paper_bgcolor="#FAFAFA", plot_bgcolor="#FAFAFA",
            xaxis=dict(visible=False), yaxis=dict(visible=False))
        return fig

    n        = len(steps)
    best_idx = opt_result.best_step_index
    node_xs  = [(i + 1) / (n + 1) for i in range(n)]
    node_y   = 0.72
    text_above = 0.93
    text_below = 0.40

    for i in range(n - 1):
        x0, x1 = node_xs[i], node_xs[i + 1]
        fig.add_shape(type="line",
            x0=x0 + 0.04, y0=node_y, x1=x1 - 0.04, y1=node_y,
            xref="paper", yref="paper",
            line=dict(color="#CCCCCC", width=2))
        fig.add_annotation(x=(x0 + x1) / 2, y=node_y + 0.04,
            text="▶", showarrow=False,
            xref="paper", yref="paper",
            font=dict(color="#AAAAAA", size=11))

    for i, step in enumerate(steps):
        x       = node_xs[i]
        is_best = (i == best_idx)
        s_color = PROXY_STATUS_COLOR.get(step.proxy_status, "#7F8C8D")
        radius  = 0.042 if is_best else 0.035

        fig.add_shape(type="circle",
            x0=x - radius, x1=x + radius,
            y0=node_y - radius * 0.8, y1=node_y + radius * 0.8,
            xref="paper", yref="paper",
            fillcolor=s_color, opacity=0.92,
            line=dict(color="gold" if is_best else "white",
                      width=3 if is_best else 1.5))

        label = f"<b>{'⭐ ' if is_best else ''}Iter {step.iteration}</b>"
        if is_best:
            label += "<br><b>BEST</b>"
        fig.add_annotation(x=x, y=node_y, text=label, showarrow=False,
            xref="paper", yref="paper",
            font=dict(color="white", size=9.5, family="Arial Black"),
            align="center")

        try:
            proxy_cfg    = load_proxy_config(opt_result.workflow_id)
            opt_names    = {p["name"] for p in proxy_cfg["optimizable_parameters"]}
            shown_params = {k: v for k, v in step.parameters.items()
                            if k in opt_names}
        except Exception:
            shown_params = step.parameters

        params_text = "<br>".join(f"{k}={v}" for k, v in shown_params.items())
        metric_text = (
            f"proxy: <b>{step.proxy_value:.4f}</b> "
            f"[{PROXY_STATUS_LABEL.get(step.proxy_status, '?')}]"
            if step.proxy_value is not None else "proxy: N/A"
        )

        fig.add_annotation(x=x, y=text_above,
            text=f"<b>Parameters:</b><br>{params_text}<br>{metric_text}",
            xref="paper", yref="paper", showarrow=True,
            arrowhead=2, arrowwidth=1.5, arrowcolor="#AAAAAA",
            ax=0, ay=30,
            font=dict(size=8.5, color="#222222"),
            bgcolor="rgba(240,240,240,0.9)",
            bordercolor=s_color, borderwidth=1.5, align="center")

        reasoning_short = step.llm_reasoning
        if len(reasoning_short) > 220:
            reasoning_short = reasoning_short[:217] + "…"

        decision_label = {
            "converged": "✅ Converged",
            "continue":  "🔄 Continue",
            "stop":      "⛔ Forced stop",
        }.get(step.llm_decision, step.llm_decision)

        fig.add_annotation(x=x, y=text_below,
            text=f"<i>{reasoning_short}</i><br><b>{decision_label}</b>",
            xref="paper", yref="paper", showarrow=True,
            arrowhead=2, arrowwidth=1.5, arrowcolor="#AAAAAA",
            ax=0, ay=-30,
            font=dict(size=8, color="#333333"),
            bgcolor="rgba(255,255,240,0.95)",
            bordercolor=s_color, borderwidth=1, align="left",
            width=max(160, 280 // n))

    parts = [
        f"<b>Workflow:</b> {opt_result.workflow_id}",
        f"<b>Iterations:</b> {opt_result.total_iterations}",
        f"<b>Total time:</b> {opt_result.total_time}s",
        f"<b>Convergence:</b> {'✅ Yes' if opt_result.converged else '⚠️ No'}",
    ]
    if opt_result.improvement_delta is not None:
        parts.append(f"<b>Proxy delta:</b> {opt_result.improvement_delta:+.4f}")

    fig.add_annotation(x=0.5, y=0.04,
        text="  |  ".join(parts),
        xref="paper", yref="paper", showarrow=False,
        font=dict(size=9, color="#333"),
        bgcolor="rgba(230,230,230,0.7)",
        bordercolor="#AAAAAA", borderwidth=1, align="center")

    fig.update_layout(
        title=dict(
            text="<b>Semantic Reasoning Pattern — Parameter Optimisation Loop</b>",
            font=dict(size=13, color="#2C3E50"), x=0.5),
        height=460,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[0, 1]),
        showlegend=False)
    return fig


# =============================================================================
# Main pipeline
# =============================================================================

def run_pipeline(user_prompt: str,
                 selected_model: str,
                 selected_file: str,
                 selected_output_dir: str):
    """
    Full processing pipeline.

    Args:
        user_prompt        : free-text task description (Italian or English)
        selected_model     : Ollama model name
        selected_file      : path to the input point cloud (from file picker or empty)
        selected_output_dir: output folder override (from folder picker or empty)
    """
    global SESSION

    cc_exe = CONFIG["cloudcompare"]["executable"]

    # Use picker values if provided, otherwise fall back to config
    output_dir = (selected_output_dir.strip()
                  if selected_output_dir and selected_output_dir.strip()
                  else CONFIG["cloudcompare"]["output_dir"])

    host    = CONFIG["ollama"]["host"]
    timeout = CONFIG["ollama"]["timeout"]
    empty   = build_reasoning_graph(None)

    # ------------------------------------------------------------------
    # File path injection
    # When the user selects a file via the picker we do NOT inject the
    # path into the prompt (the LLM may corrupt spaces → underscores).
    # Instead we pass only the task description to the LLM and then
    # forcefully override cloud_input AFTER intent recognition.
    # ------------------------------------------------------------------
    effective_prompt = user_prompt.strip()
    picker_file      = selected_file.strip() if selected_file else ""

    # Only inject path into prompt when NO picker file is available
    # and the prompt itself does not already reference a path.
    if not picker_file and not _has_file_path(effective_prompt):
        pass  # nothing to inject — user must specify path in the prompt

    if not effective_prompt:
        return ("Please enter a task description.", "", "", "", "", empty)

    # STEP 1 — Intent Recognition
    try:
        workflow_call = parse_intent(
            user_prompt=effective_prompt, model=selected_model,
            host=host, timeout=timeout, registry_path="registry.yaml"
        )
    except ValueError as e:
        return ("No workflow identified.\n\n" + str(e),
                "", "", "", "", empty)
    except Exception as e:
        return (f"Ollama connection error. Make sure the service is running.\n\n{e}",
                "", "", "", "", empty)

    # ------------------------------------------------------------------
    # Path override: if the user selected a file via the OS picker,
    # inject the exact path directly into the parameters — bypassing
    # the LLM which may corrupt spaces, backslashes or special chars.
    # ------------------------------------------------------------------
    if picker_file:
        # Normalise separators but preserve spaces
        safe_path = picker_file.replace("\\", "/")
        for key in ("cloud_input", "cloud_reference", "cloud_to_align"):
            if key in workflow_call.parameters or key == "cloud_input":
                workflow_call.parameters[key] = safe_path
                logger.info(f"Picker path injected directly → {key} = {safe_path}")
                break

    wf_name = get_workflow_name(workflow_call.workflow_id)
    intent_summary = (
        f"Workflow  : {workflow_call.workflow_id} — {wf_name}\n"
        f"Intent    : {workflow_call.raw_intent}\n"
        f"Confidence: {workflow_call.confidence:.0%}\n\n"
        "Extracted parameters:\n"
        + "\n".join(f"  {k}: {v}" for k, v in workflow_call.parameters.items())
    )

    # STEP 2 — Initial CLI building
    try:
        initial_command, initial_validation = build_command(
            workflow_call=workflow_call, cc_executable=cc_exe,
            output_dir=output_dir, registry_path="registry.yaml"
        )
    except Exception as e:
        return (intent_summary, f"CLI build error:\n{e}", "", "", "", empty)

    if not initial_validation.is_valid:
        msgs = []
        if initial_validation.missing_required:
            msgs.append("Missing parameters: " + ", ".join(initial_validation.missing_required))
        if initial_validation.invalid_parameters:
            msgs.append("Invalid:\n" + "\n".join(initial_validation.invalid_parameters))
        return (intent_summary, "Validation failed:\n" + "\n".join(msgs),
                "", "", "", empty)

    # STEP 3 — Parameter optimisation
    is_optimisable = workflow_call.workflow_id not in NON_OPTIMIZABLE
    opt_result     = None
    final_command  = initial_command
    final_params   = initial_validation.resolved_parameters
    cli_summary    = ""

    if is_optimisable:
        opt_result = optimize_parameters(
            workflow_call   = workflow_call,
            base_validation = initial_validation,
            cc_executable   = cc_exe,
            output_dir      = output_dir,
            model           = selected_model,
            host            = host,
            registry_path   = "registry.yaml",
            proxy_path      = "proxy_metrics.yaml"
        )

        if opt_result.optimizable and opt_result.steps:
            best_step     = opt_result.steps[opt_result.best_step_index]
            final_command = best_step.command
            final_params  = best_step.parameters
            cli_summary   = (
                "Initial parameters:\n"
                + "\n".join(
                    f"  {k}: {v}"
                    for k, v in initial_validation.resolved_parameters.items()
                    if k in {p for s in opt_result.steps for p in s.parameters})
                + f"\n\nOptimised parameters (iteration {best_step.iteration}):\n"
                + "\n".join(f"  {k}: {v}" for k, v in final_params.items())
                + f"\n\nIterations run   : {opt_result.total_iterations}"
                + f"\nConvergence      : {'✅ Yes' if opt_result.converged else '⚠️ Partial'}"
                + f"\nOptimisation time: {opt_result.total_time}s"
                + f"\n\nFinal command:\n{final_command}"
            )
        else:
            cli_summary = (
                f"Optimisation skipped: {opt_result.skip_reason or 'N/A'}\n\n"
                f"Base command:\n{initial_command}"
            )
    else:
        cli_summary = (
            "Non-optimisable workflow (user-defined parameters).\n\n"
            f"Command:\n{initial_command}"
        )

    reasoning_graph = build_reasoning_graph(opt_result)

    # STEP 4 — CloudCompare execution
    result   = execute_command(final_command, workflow_call.workflow_id, output_dir)
    log_path = save_execution_log(result, os.path.join(output_dir, "logs"))

    # Per workflow con EXTRACT_CC: se MERGE_CLOUDS non ha ridotto a 1 file,
    # elimina i frammenti minori e mantieni solo il file più grande
    if result.success and result.output_files:
        result.output_files = keep_largest_file(
            result.output_files, workflow_call.workflow_id
        )

    # ── WF-16: RANSAC cylinder fitting (Python post-processing) ─────────────
    # CloudCompare ha già filtrato le superfici verticali tramite dip filter.
    # Il RANSAC fitting viene eseguito sul LAS prodotto da CloudCompare,
    # individuando i singoli cilindri (colonne) e labellando ogni punto.
    ransac_result = None
    if (workflow_call.workflow_id == "WF-16"
            and result.success
            and result.output_files
            and RANSAC_AVAILABLE):

        cc_las    = result.output_files[0]
        ransac_out = os.path.join(
            output_dir,
            f"WF-16_columns_ransac_{datetime.now().strftime('%Y%m%d_%H%M%S')}_v1.las"
        )

        logger.info(f"WF-16 RANSAC: fitting cylinders on '{cc_las}'")

        ransac_result = fit_cylinders_ransac(
            input_las_path   = cc_las,
            output_las_path  = ransac_out,
            ransac_threshold = float(final_params.get("ransac_threshold", 0.03)),
            min_inliers      = int(final_params.get("min_inliers", 100)),
            min_radius       = float(final_params.get("min_radius", 0.05)),
            max_radius       = float(final_params.get("max_radius", 1.50)),
            max_columns      = int(final_params.get("max_columns", 30)),
        )

        if ransac_result.success and ransac_result.n_columns > 0:
            result.output_files = [ransac_out]
            logger.info(f"WF-16 RANSAC: {ransac_result.n_columns} columns detected")
        elif not ransac_result.success:
            logger.warning(f"WF-16 RANSAC failed: {ransac_result.error_message}")
            # Mantiene l'output CloudCompare come fallback

    # ── WF-17: RANSAC vault/dome fitting (Python post-processing) ────────────
    # CloudCompare ha già filtrato le superfici con Dip 25-75° e curvatura.
    # Il RANSAC fitting classifica ogni elemento come cupola (Sphere 3D)
    # o volta a botte (Circle 2D sulla proiezione XZ), labellando i punti.
    ransac_vault_result = None
    if (workflow_call.workflow_id == "WF-17"
            and result.success
            and result.output_files
            and RANSAC_VAULT_AVAILABLE):

        cc_las     = result.output_files[0]
        vault_out  = os.path.join(
            output_dir,
            f"WF-17_vaults_ransac_{datetime.now().strftime('%Y%m%d_%H%M%S')}_v1.las"
        )

        logger.info(f"WF-17 RANSAC: fitting vaults/domes on '{cc_las}'")

        ransac_vault_result = fit_vaults_ransac(
            input_las_path   = cc_las,
            output_las_path  = vault_out,
            ransac_threshold = float(final_params.get("ransac_threshold",  0.05)),
            min_inliers      = int(final_params.get("min_inliers",         150)),
            dome_min_radius  = float(final_params.get("dome_min_radius",   0.50)),
            dome_max_radius  = float(final_params.get("dome_max_radius",   15.0)),
            barrel_min_radius= float(final_params.get("barrel_min_radius", 0.50)),
            barrel_max_radius= float(final_params.get("barrel_max_radius", 15.0)),
            barrel_min_arc   = float(final_params.get("barrel_min_arc",    45.0)),
            max_elements     = int(final_params.get("max_vault_elements",  20)),
        )

        if ransac_vault_result.success and ransac_vault_result.n_elements > 0:
            result.output_files = [vault_out]
            logger.info(
                f"WF-17 RANSAC: {ransac_vault_result.n_elements} elements "
                f"(domes={ransac_vault_result.n_domes}, "
                f"barrels={ransac_vault_result.n_barrel_vaults})"
            )
        elif not ransac_vault_result.success:
            logger.warning(f"WF-17 RANSAC failed: {ransac_vault_result.error_message}")

    if result.success and result.output_files:
        result.output_files = rename_output_files(
            result.output_files,
            workflow_call.workflow_id,
            extract_semantic_tag(effective_prompt)
        )

    if result.success:
        exec_summary = (
            f"✅ Completed in {result.execution_time_seconds}s\n\n"
        )
        # For WF-16 show RANSAC cylinder detection results
        if workflow_call.workflow_id == "WF-16" and ransac_result is not None:
            if ransac_result.success and ransac_result.n_columns > 0:
                exec_summary += (
                    f"── RANSAC Cylinder Detection ──\n"
                    f"  Columns detected       : {ransac_result.n_columns}\n"
                    f"  Input points           : {ransac_result.total_input_pts:,}\n"
                    f"  Labelled points        : {ransac_result.total_labelled:,} "
                    f"({ransac_result.labelling_ratio:.1%})\n\n"
                )
                for cyl in ransac_result.cylinders:
                    exec_summary += (
                        f"  Column {cyl.column_id:02d}: "
                        f"radius={cyl.radius*100:.1f} cm  "
                        f"height={cyl.height:.2f} m  "
                        f"inliers={cyl.inlier_count}\n"
                    )
                exec_summary += "\n"
            elif not ransac_result.success:
                exec_summary += (
                    f"── RANSAC ──\n"
                    f"  ⚠️ RANSAC failed: {ransac_result.error_message}\n"
                    f"  Fallback: CloudCompare dip-filter output used.\n\n"
                )
        # For WF-17 show RANSAC vault/dome detection results
        if workflow_call.workflow_id == "WF-17" and ransac_vault_result is not None:
            if ransac_vault_result.success and ransac_vault_result.n_elements > 0:
                exec_summary += (
                    f"── RANSAC Vault / Dome Detection ──\n"
                    f"  Elementi rilevati     : {ransac_vault_result.n_elements}\n"
                    f"    Cupole (Sphere)     : {ransac_vault_result.n_domes}\n"
                    f"    Volte a botte       : {ransac_vault_result.n_barrel_vaults}\n"
                    f"  Punti input           : {ransac_vault_result.total_input_pts:,}\n"
                    f"  Punti labellati       : {ransac_vault_result.total_labelled:,} "
                    f"({ransac_vault_result.labelling_ratio:.1%})\n\n"
                )
                for el in ransac_vault_result.elements:
                    if el.shape_type == "dome":
                        exec_summary += (
                            f"  Elemento {el.element_id:02d} [CUPOLA]: "
                            f"r={el.radius:.2f}m  "
                            f"centro=({el.centre_x:.2f}, {el.centre_y:.2f}, {el.centre_z:.2f})  "
                            f"inliers={el.inlier_count}\n"
                        )
                    else:
                        exec_summary += (
                            f"  Elemento {el.element_id:02d} [VOLTA A BOTTE]: "
                            f"r={el.arc_radius:.2f}m  "
                            f"arco={el.arc_span_deg:.0f}°  "
                            f"inliers={el.inlier_count}\n"
                        )
                exec_summary += "\n"
            elif not ransac_vault_result.success:
                exec_summary += (
                    f"── RANSAC Volte ──\n"
                    f"  ⚠️ RANSAC non riuscito: {ransac_vault_result.error_message}\n"
                    f"  Fallback: output filtro dip di CloudCompare utilizzato.\n\n"
                )
        if workflow_call.workflow_id == "WF-02":
            z_min  = final_params.get("z_min_detected")
            z_abs  = final_params.get("cut_position_absolute",
                                      final_params.get("cut_position", "?"))
            z_rel  = final_params.get("cut_position", "?")
            thick  = final_params.get("thickness", 0.05)
            if z_min is not None:
                exec_summary += (
                    f"── Elevation reference ──\n"
                    f"  Cloud Z min (floor)    : {z_min:.4f} m  (absolute)\n"
                    f"  Requested elevation    : {z_rel} m  (relative to floor)\n"
                    f"  Absolute Z of section  : {z_abs:.4f} m\n"
                    f"  Slice thickness        : {float(thick)*100:.1f} cm\n"
                    f"  Filter range           : [{final_params.get('cut_min','?')}, "
                    f"{final_params.get('cut_max','?')}] m  (absolute)\n\n"
                )
            else:
                exec_summary += (
                    f"── Elevation reference ──\n"
                    f"  ⚠️  Z_min not detected — cut_position treated as absolute Z\n"
                    f"  Section at Z = {z_rel} m  (absolute)\n\n"
                )
        exec_summary += (
            f"── Output files ({len(result.output_files)}) ──\n"
            + "\n".join(f"  📄 {f}" for f in result.output_files)
            + f"\n\n── Log ──\n  📋 {log_path}"
        )
    else:
        exec_summary = f"❌ Failed ({result.execution_time_seconds}s)\n\n{result.error_message}"

    # STEP 5 — Normative evaluation
    evaluation   = None
    eval_summary = "Evaluation not available."
    try:
        evaluation = evaluate_result(
            execution_result   = result,
            workflow_id        = workflow_call.workflow_id,
            workflow_name      = wf_name,
            model              = selected_model,
            host               = host,
            norms_path         = "norms.yaml",
            workflow_parameters= final_params
        )
        emoji = STATUS_EMOJI.get(evaluation.compliance_status, "ℹ️")
        eval_summary  = f"{emoji} {evaluation.compliance_label}\n"
        eval_summary += f"Confidence: {evaluation.confidence:.0%}\n\n"
        if evaluation.metrics_extracted:
            eval_summary += "Metrics:\n" + "\n".join(
                f"  {k}: {v}" for k, v in evaluation.metrics_extracted.items()
            ) + "\n\n"
        eval_summary += f"Interpretation:\n{evaluation.interpretation}\n\n"
        if evaluation.recommendations:
            eval_summary += "Recommendations:\n" + "\n".join(
                f"  • {r}" for r in evaluation.recommendations
            )
    except Exception as e:
        eval_summary = f"Evaluation error: {e}"

    # ------------------------------------------------------------------
    # STEP 5b — WF-02 adaptive slice loop
    # If the section extraction returns non-compliant, increase thickness
    # by 1 cm per attempt, up to 5 additional iterations.
    # Intermediate output files are tracked and deleted at convergence —
    # only the final (best) result is kept on disk.
    # ------------------------------------------------------------------
    if (workflow_call.workflow_id == "WF-02"
            and evaluation is not None
            and evaluation.compliance_status == "non_compliant"):

        WF02_MAX_RETRIES    = 5
        WF02_THICKNESS_STEP = 0.01   # 1 cm

        current_thickness  = float(final_params.get("thickness", 0.05))
        intermediate_files = list(result.output_files)   # files from initial run

        adaptive_log = [
            "\n── WF-02 Adaptive Slice Loop ──",
            f"  Initial thickness : {current_thickness*100:.1f} cm → non-compliant",
        ]

        for retry in range(1, WF02_MAX_RETRIES + 1):
            current_thickness = round(current_thickness + WF02_THICKNESS_STEP, 6)
            adaptive_log.append(
                f"  Attempt {retry}/{WF02_MAX_RETRIES} : thickness = {current_thickness*100:.1f} cm"
            )
            logger.info(f"WF-02 adaptive retry {retry} — thickness={current_thickness}")

            from schemas import WorkflowCall as _WC
            retry_call = _WC(
                workflow_id = "WF-02",
                parameters  = {**final_params, "thickness": current_thickness},
                confidence  = workflow_call.confidence,
                raw_intent  = workflow_call.raw_intent,
            )
            try:
                retry_cmd, retry_val = build_command(
                    retry_call, cc_exe, output_dir, registry_path="registry.yaml"
                )
            except Exception as e:
                adaptive_log.append(f"    CLI build error: {e}")
                break

            if not retry_val.is_valid:
                adaptive_log.append(f"    Validation failed: {retry_val.invalid_parameters}")
                break

            retry_result = execute_command(retry_cmd, "WF-02", output_dir)

            if retry_result.success and retry_result.output_files:
                retry_result.output_files = rename_output_files(
                    retry_result.output_files, "WF-02",
                    extract_semantic_tag(effective_prompt)
                )

            try:
                retry_eval = evaluate_result(
                    execution_result = retry_result,
                    workflow_id      = "WF-02",
                    workflow_name    = wf_name,
                    model            = selected_model,
                    host             = host,
                    norms_path       = "norms.yaml"
                )
            except Exception as e:
                adaptive_log.append(f"    Evaluation error: {e}")
                # Track files even on eval error, will be cleaned up
                intermediate_files.extend(retry_result.output_files)
                break

            status_icon = STATUS_EMOJI.get(retry_eval.compliance_status, "ℹ️")
            adaptive_log.append(f"    → {status_icon} {retry_eval.compliance_label}")

            if retry_eval.compliance_status != "non_compliant":
                # ── Converged: delete all intermediate files ──────────────
                deleted, failed = [], []
                for fpath in intermediate_files:
                    try:
                        p = Path(fpath)
                        if p.exists():
                            p.unlink()
                            deleted.append(p.name)
                            logger.info(f"Intermediate file deleted: {fpath}")
                    except Exception as del_err:
                        failed.append(fpath)
                        logger.warning(f"Could not delete intermediate file {fpath}: {del_err}")

                if deleted:
                    adaptive_log.append(
                        f"  🗑️  Intermediate files removed: {', '.join(deleted)}"
                    )
                if failed:
                    adaptive_log.append(
                        f"  ⚠️  Could not remove: {', '.join(Path(f).name for f in failed)}"
                    )

                result     = retry_result
                evaluation = retry_eval
                final_params["thickness"] = current_thickness
                adaptive_log.append(
                    f"  ✅ Converged at thickness = {current_thickness*100:.1f} cm"
                )
                log_path2 = save_execution_log(result, os.path.join(output_dir, "logs"))
                exec_summary = (
                    f"✅ Completed in {result.execution_time_seconds}s"
                    f"  (adaptive slice: thickness = {current_thickness*100:.1f} cm)\n\n"
                    f"── Output file (final result) ──\n"
                    + "\n".join(f"  📄 {f}" for f in result.output_files)
                    + f"\n\n── Log ──\n  📋 {log_path2}"
                )
                emoji2 = STATUS_EMOJI.get(evaluation.compliance_status, "ℹ️")
                eval_summary  = f"{emoji2} {evaluation.compliance_label}\n"
                eval_summary += f"Confidence: {evaluation.confidence:.0%}\n\n"
                if evaluation.metrics_extracted:
                    eval_summary += "Metrics:\n" + "\n".join(
                        f"  {k}: {v}" for k, v in evaluation.metrics_extracted.items()
                    ) + "\n\n"
                eval_summary += f"Interpretation:\n{evaluation.interpretation}\n\n"
                if evaluation.recommendations:
                    eval_summary += "Recommendations:\n" + "\n".join(
                        f"  • {r}" for r in evaluation.recommendations
                    )
                break
            else:
                # Non-converged: track files for later cleanup
                intermediate_files.extend(retry_result.output_files)

        else:
            # Max retries reached without convergence — clean up all
            # intermediate files except the very last one (best attempt)
            keep = set(result.output_files)   # keep original (first) attempt
            for fpath in intermediate_files:
                if fpath not in keep:
                    try:
                        p = Path(fpath)
                        if p.exists():
                            p.unlink()
                            logger.info(f"Cleanup — deleted: {fpath}")
                    except Exception:
                        pass
            adaptive_log.append(
                f"  ⚠️ Max retries reached ({WF02_MAX_RETRIES}). "
                f"Best thickness = {current_thickness*100:.1f} cm — still non-compliant. "
                f"Intermediate files removed."
            )

        eval_summary += "\n" + "\n".join(adaptive_log)

    SESSION.append(SessionEntry(
        workflow_id       = workflow_call.workflow_id,
        workflow_name     = wf_name,
        user_prompt       = effective_prompt,
        parameters        = final_params,
        command           = final_command,
        execution_result  = result,
        evaluation_result = evaluation
    ))

    full_log = f"--- STDOUT ---\n{result.stdout}\n\n--- STDERR ---\n{result.stderr}"

    return (intent_summary, cli_summary, exec_summary, eval_summary,
            full_log, reasoning_graph)


# =============================================================================
# Session helpers
# =============================================================================

def generate_session_report():
    global SESSION
    if not SESSION:
        return "No processing in the current session. Run at least one workflow first."
    output_dir  = CONFIG["cloudcompare"]["output_dir"]
    ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(output_dir, "reports", f"report_{ts}.docx")
    try:
        return generate_report(SESSION, report_path, output_dir)
    except Exception as e:
        logger.error(f"Report error: {e}", exc_info=True)
        return f"Error: {e}"


def clear_session():
    global SESSION
    SESSION = []
    return "Session cleared."


# =============================================================================
# Credits
# =============================================================================

CREDITS_TEXT = """
## Credits

This application is a proof-of-concept developed by:

**Riccardo Tavolare** — [riccardo.tavolare@poliba.it](mailto:riccardo.tavolare@poliba.it)

**Valeria Cera** — [valeria.cera@unina.it](mailto:valeria.cera@unina.it)

as part of the study:

> *"Reflexion3D: A Semantic Control Framework for Computational Processing
> of Architectural Point Clouds Using Large Language Models and Adaptive Reasoning"*
> — 2026

---

Distribution for commercial purposes is **prohibited**.
Any use of or reference to this software must be **explicitly cited**.

**Version 0.6 — beta**
"""


# =============================================================================
# Interface
# =============================================================================

def build_interface():

    total_wf = sum(len(v["workflows"]) for v in WORKFLOW_CATALOG.values())
    opt_wf   = total_wf - len(NON_OPTIMIZABLE)

    with gr.Blocks(title=CONFIG["app"]["title"]) as demo:

        gr.Markdown(f"# {CONFIG['app']['title']}")
        gr.Markdown("---")

        # ── Tab: Run ─────────────────────────────────────────────────────────
        with gr.Tab("Run"):

            # ── File and folder selectors ────────────────────────────────────
            gr.Markdown("#### Input file and output folder")
            with gr.Row():
                with gr.Column(scale=4):
                    selected_file_box = gr.Textbox(
                        label="Point cloud file",
                        placeholder="Click 'Browse file…' or type the full path here",
                        interactive=True,
                        lines=1,
                    )
                with gr.Column(scale=1, min_width=160):
                    file_btn = gr.Button("📂  Browse file…", variant="secondary")

            with gr.Row():
                with gr.Column(scale=4):
                    selected_dir_box = gr.Textbox(
                        label="Output folder",
                        value=CONFIG["cloudcompare"]["output_dir"],
                        placeholder="Click 'Browse folder…' or type the path here",
                        interactive=True,
                        lines=1,
                    )
                with gr.Column(scale=1, min_width=160):
                    dir_btn = gr.Button("📁  Browse folder…", variant="secondary")

            file_btn.click(fn=pick_point_cloud,  outputs=[selected_file_box])
            dir_btn.click(fn=pick_output_folder, outputs=[selected_dir_box])

            gr.Markdown("---")

            # ── Prompt + model + run ─────────────────────────────────────────
            gr.Markdown("#### Task description")
            with gr.Row():
                with gr.Column(scale=3):
                    prompt_input = gr.Textbox(
                        label="Describe the processing task (Italian or English)",
                        placeholder=(
                            "e.g.: Extract a section at elevation 1.5m\n"
                            "e.g.: Segment vertical walls\n"
                            "e.g.: Remove noise from the cloud\n"
                            "e.g.: Calculate roughness with 5cm radius\n"
                            "e.g.: Extract columns from the scan\n"
                            "(if no file is specified in the text, the selected file above is used)"
                        ),
                        lines=4
                    )
                with gr.Column(scale=1):
                    model_selector = gr.Dropdown(
                        label="LLM Model",
                        choices=["qwen2.5:7b", "llama3.1:8b", "mistral-nemo"],
                        value=CONFIG["ollama"]["model"]
                    )
                    run_button = gr.Button("▶  Run", variant="primary")

            gr.Markdown("---")
            gr.Markdown("### Pipeline results")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Passo 1 — Riconoscimento intento**")
                    out_intent = gr.Textbox(label="Workflow and parameters",
                                            lines=8, interactive=False)
                with gr.Column():
                    gr.Markdown("**Passo 2 / 3 — Costruzione CLI + Ottimizzazione**")
                    out_cli = gr.Textbox(label="Optimised parameters and command",
                                         lines=8, interactive=False)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Passo 4 — Esecuzione CloudCompare**")
                    out_result = gr.Textbox(label="Result",
                                            lines=8, interactive=False)
                with gr.Column():
                    gr.Markdown("**Passo 5 — Valutazione normativa**")
                    out_eval = gr.Textbox(label="Compliance and interpretation",
                                          lines=8, interactive=False)

            gr.Markdown("**Debug log**")
            out_log = gr.Textbox(label="CloudCompare output",
                                  lines=4, interactive=False)

            gr.Markdown("---")
            gr.Markdown("### Semantic Reasoning Pattern — Parameter Optimisation")
            gr.Markdown(
                "_The graph shows each iteration of the optimisation loop: "
                "parameters used, proxy metric value, LLM reasoning and decision. "
                "The ⭐ node marks the best iteration._"
            )
            reasoning_graph_out = gr.Plot(label="")

            gr.Markdown("---")
            gr.Markdown("#### Prompt examples")
            gr.Examples(
                examples=[
                    ["Compare C:/data/2022.las and C:/data/2024.las for changes > 3cm"],
                    ["Extract a section at elevation 1.5m from C:/data/church.las"],
                    ["Check density of C:/data/survey.las with threshold 50 pt/m2"],
                    ["Segment vertical walls from C:/data/building.las"],
                    ["Remove noise from C:/data/scan.las"],
                    ["Calculate roughness of C:/data/facade.las with 3cm radius"],
                    ["Calculate Gaussian curvature of C:/data/vault.las"],
                    ["BIM verification: C:/data/model.ply vs C:/data/scan.las"],
                    ["Extract geometric features from C:/data/column.las"],
                    ["Align C:/data/station1.las with C:/data/station2.las"],
                    ["Generate elevation map from C:/data/survey.las"],
                    ["Colour C:/data/building.las by surface orientation"],
                    ["Subsample C:/data/cloud.las with 2cm step"],
                    ["Extract columns from C:/data/church.las"],
                    ["Segment vaults and domes from C:/data/interior.las"],
                    ["Extract barrel vault from C:/data/nave.las"],
                ],
                inputs=prompt_input
            )

            run_button.click(
                fn=run_pipeline,
                inputs=[prompt_input, model_selector,
                        selected_file_box, selected_dir_box],
                outputs=[out_intent, out_cli, out_result, out_eval,
                         out_log, reasoning_graph_out]
            )

        # ── Tab: Report ──────────────────────────────────────────────────────
        with gr.Tab("Report"):
            gr.Markdown("### Technical-scientific report generation")
            with gr.Row():
                gen_btn   = gr.Button("Generate report (.docx)",
                                       variant="primary", scale=2)
                clear_btn = gr.Button("Clear session", variant="stop", scale=1)
            report_status = gr.Textbox(label="Generated report path",
                                        lines=2, interactive=False)
            gen_btn.click(fn=generate_session_report, outputs=[report_status])
            clear_btn.click(fn=clear_session, outputs=[report_status])

        # ── Tab: Workflow Catalogue ──────────────────────────────────────────
        with gr.Tab("Workflow Catalogue"):
            gr.Markdown(
                f"### {total_wf} workflows — "
                f"{opt_wf} with active optimisation (up to 6 iterations), "
                f"{len(NON_OPTIMIZABLE)} fixed"
            )
            gr.Markdown(
                "Workflows marked 🔧 support automatic iterative parameter "
                "optimisation. WF-02, WF-11, WF-13, WF-14, WF-15 are not "
                "optimisable (user-defined parameters or output is already the metric)."
            )
            for cat_name, cat_data in WORKFLOW_CATALOG.items():
                with gr.Accordion(
                    f"{cat_name} — {len(cat_data['workflows'])} workflow(s)",
                    open=False
                ):
                    rows = []
                    for wf_id, wf_name in cat_data["workflows"]:
                        opt = "🔧 Yes" if wf_id not in NON_OPTIMIZABLE else "—"
                        rows.append([wf_id, wf_name, opt])
                    gr.Dataframe(
                        value=rows,
                        headers=["ID", "Name", "Optimisation"],
                        interactive=False
                    )

        # ── Tab: Configuration ───────────────────────────────────────────────
        with gr.Tab("Configuration"):
            gr.Markdown(f"""
### Current configuration

| Parameter | Value |
|---|---|
| LLM model | `{CONFIG["ollama"]["model"]}` |
| Ollama server | `{CONFIG["ollama"]["host"]}` |
| CloudCompare | `{CONFIG["cloudcompare"]["executable"]}` |
| Default output directory | `{CONFIG["cloudcompare"]["output_dir"]}` |
| Total workflows | {total_wf} |
| Optimisable workflows | {opt_wf} |
| Fixed workflows | {len(NON_OPTIMIZABLE)} (WF-02/11/13/14/15/17) |
| Optimisation iterations (max) | 6 per workflow |

---

### Technical stack

| Component | Technology | Role |
|---|---|---|
| LLM runtime | Ollama (local, no cloud) | Intent recognition + optimisation |
| Default model | qwen2.5:7b | Configurable per session |
| Workflow ontology | registry.yaml | Knowledge layer — ICAR/17 domain |
| Proxy ontology | proxy_metrics.yaml | Optimisation configuration |
| Normative ontology | norms.yaml | UNI 11182 / GeRMA / USIBD LOA |
| Controllo automatico parametri | Pydantic v2 | Verifica tipi e vincoli prima dell'esecuzione CLI |
| 3D processing | CloudCompare CLI | Headless subprocess |
| Optimisation pattern | Reflexion (Shinn et al., 2023) | Iterative LLM parameter refinement |
| Evaluation | LLM + norms.yaml | Normative interpretation |
| Report generation | python-docx | Structured Word report |
""")

        # ── Tab: Credits ─────────────────────────────────────────────────────
        with gr.Tab("Credits"):
            gr.Markdown(CREDITS_TEXT)

    return demo


# =============================================================================
# Launch
# =============================================================================

if __name__ == "__main__":
    logger.info(f"Starting: {CONFIG['app']['title']}")
    demo = build_interface()
    demo.launch(server_port=None, share=False, inbrowser=True,
                theme=gr.themes.Soft())
