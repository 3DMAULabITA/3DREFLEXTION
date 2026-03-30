# =============================================================================
# result_evaluator.py — Valutazione automatica dei risultati
#
# Questo modulo implementa la Direzione #2:
# dopo ogni esecuzione CloudCompare, l'LLM interpreta le metriche
# prodotte contestualizzandole rispetto alle normative di settore
# codificate in norms.yaml.
#
# Il risultato e' una valutazione scientifica strutturata che include:
# - stato di conformita' alle norme
# - interpretazione delle metriche
# - raccomandazioni operative
# - riferimenti normativi specifici
# =============================================================================

import re
import yaml
import json
import logging
import ollama
from typing import Optional
from pydantic import BaseModel

logger = logging.getLogger(__name__)


# =============================================================================
# Schema della valutazione
# =============================================================================

class NormativeReference(BaseModel):
    code: str
    description: str
    relevant_threshold: Optional[str] = None


class EvaluationResult(BaseModel):
    """Risultato della valutazione scientifica di un'esecuzione."""
    workflow_id:           str
    compliance_status:     str          # "compliant" / "warning" / "non_compliant" / "not_applicable"
    compliance_label:      str          # testo leggibile dello stato
    metrics_extracted:     dict         # metriche numeriche estratte dal log
    interpretation:        str          # interpretazione scientifica in linguaggio naturale
    recommendations:       list[str]    # lista di raccomandazioni operative
    normative_references:  list[str]    # norme citate nella valutazione
    confidence:            float        # 0.0-1.0: confidenza nella valutazione


# =============================================================================
# Estrazione metriche dal log CloudCompare
# =============================================================================

def extract_metrics_from_log(stdout: str, workflow_id: str) -> dict:
    """
    Parsa lo stdout di CloudCompare ed estrae le metriche numeriche.
    I pattern di ricerca coprono i formati di output delle versioni 2.11-2.14.
    """
    metrics = {}

    # Pattern generici per distanze (C2C, C2M)
    patterns = {
        "mean_distance": [
            r"mean\s+dist(?:ance)?\s*[=:]\s*([\d.]+)",
            r"average\s+dist(?:ance)?\s*[=:]\s*([\d.]+)",
            r"mean\s*=\s*([\d.]+)\s*(?:m|mm)?",
        ],
        "std_deviation": [
            r"std\.?\s*dev\.?\s*[=:]\s*([\d.]+)",
            r"sigma\s*[=:]\s*([\d.]+)",
            r"r\.?m\.?s\.?\s*[=:]\s*([\d.]+)",
        ],
        "max_distance": [
            r"max\s+dist(?:ance)?\s*[=:]\s*([\d.]+)",
            r"maximum\s*[=:]\s*([\d.]+)",
        ],
        "icp_rms": [
            r"final\s+rms\s*[=:]\s*([\d.]+)",
            r"registration\s+rms\s*[=:]\s*([\d.]+)",
        ],
        "point_count": [
            r"(\d+)\s+points?\s+(?:saved|loaded|written)",
            r"cloud\s+has\s+(\d+)\s+points?",
        ],
        "removed_points": [
            r"(\d+)\s+points?\s+(?:removed|filtered|rejected)",
        ],
    }

    stdout_lower = stdout.lower()
    for metric_name, pattern_list in patterns.items():
        for pattern in pattern_list:
            match = re.search(pattern, stdout_lower)
            if match:
                try:
                    metrics[metric_name] = float(match.group(1))
                    break
                except (ValueError, IndexError):
                    continue

    # Calcolo rapporto di riduzione per WF-05 se disponibili i conteggi
    if workflow_id == "WF-05":
        counts = re.findall(r"(\d+)\s+points?\s+(?:saved|loaded)", stdout_lower)
        if len(counts) >= 2:
            original = float(counts[0])
            reduced  = float(counts[-1])
            if original > 0:
                metrics["reduction_ratio"] = round((1 - reduced / original) * 100, 1)

    # Stima percentuale punti rimossi per WF-06
    if workflow_id == "WF-06" and "removed_points" in metrics and "point_count" in metrics:
        total = metrics["point_count"] + metrics["removed_points"]
        if total > 0:
            metrics["removed_points_percent"] = round(
                metrics["removed_points"] / total * 100, 1
            )

    logger.info(f"Metriche estratte per {workflow_id}: {metrics}")
    return metrics


# =============================================================================
# Caricamento soglie normative
# =============================================================================

def load_norms(workflow_id: str,
               norms_path: str = "norms.yaml") -> dict:
    """Carica le soglie normative per il workflow specificato."""
    try:
        with open(norms_path, "r", encoding="utf-8") as f:
            all_norms = yaml.safe_load(f)
        return all_norms.get(workflow_id, {})
    except FileNotFoundError:
        logger.warning(f"norms.yaml non trovato — valutazione senza riferimenti normativi")
        return {}


def build_norms_summary(norms_data: dict) -> str:
    """Costruisce una descrizione testuale delle soglie normative da passare all'LLM."""
    if not norms_data:
        return "Nessuna norma specifica disponibile per questo workflow."

    lines = []
    for norm in norms_data.get("norms", []):
        lines.append(f"Norma: {norm['code']} — {norm['description']}")
        for th in norm.get("thresholds", []):
            lines.append(f"  Metrica: {th['label']} ({th['unit']})")
            for key, val in th.items():
                if key not in ("metric", "label", "unit") and isinstance(val, dict):
                    lines.append(f"    {key}: max={val.get('max', 'N/A')} "
                                 f"min={val.get('min', 'N/A')} — {val.get('label', '')}")
        lines.append("")

    context = norms_data.get("interpretation_context", "")
    if context:
        lines.append(f"Contesto interpretativo: {context.strip()}")

    return "\n".join(lines)


# =============================================================================
# Prompt di sistema per la valutazione
# =============================================================================

def build_evaluation_prompt(workflow_id: str,
                              workflow_name: str,
                              metrics: dict,
                              norms_summary: str,
                              execution_time: float,
                              output_files: list[str],
                              extra_context: dict | None = None) -> str:
    """
    Builds the scientific evaluation prompt.
    The LLM receives metrics + normative context and produces a structured JSON evaluation.
    """
    metrics_text = "\n".join(f"  {k}: {v}" for k, v in metrics.items()) if metrics \
                   else "  No numeric metrics extracted from the log."

    files_text = "\n".join(f"  {f}" for f in output_files) if output_files \
                 else "  No output files produced."

    context_text = ""
    if extra_context:
        context_text = "\nADDITIONAL CONTEXT FROM USER PARAMETERS:\n"
        for k, v in extra_context.items():
            context_text += f"  {k}: {v}\n"

    return f"""You are an expert in architectural surveying and built heritage diagnostics (ICAR/17 domain).

You have just executed workflow "{workflow_id} — {workflow_name}" with CloudCompare.
Evaluate the results scientifically.

METRICS EXTRACTED FROM THE LOG:
{metrics_text}

EXECUTION TIME: {execution_time}s

OUTPUT FILES:
{files_text}
{context_text}
APPLICABLE NORMATIVE REFERENCES:
{norms_summary}

Produce a structured scientific evaluation.
Reply EXCLUSIVELY with valid JSON in the following format:

{{
  "compliance_status": "compliant|warning|non_compliant|not_applicable",
  "compliance_label": "short status text (e.g. 'Compliant with UNI 11182 Class II')",
  "interpretation": "scientific interpretation in 2–4 sentences in English. Cite numeric values when available.",
  "recommendations": [
    "first concrete operational recommendation",
    "second recommendation if needed"
  ],
  "normative_references": [
    "norm code cited"
  ],
  "confidence": 0.85
}}

RULES:
- If no numeric metrics are available, base the evaluation on the workflow type and the files produced.
- Recommendations must be concrete and operational, not generic.
- Confidence (0.0–1.0) reflects data availability: high when numeric metrics are present, low otherwise.
- Reply ONLY with valid JSON. Zero text before or after.
"""


# =============================================================================
# Chiamata LLM per la valutazione
# =============================================================================

def call_evaluator_llm(prompt: str,
                        model: str,
                        host: str) -> dict:
    """Chiama Ollama per la valutazione e parsa il JSON risultante."""
    client = ollama.Client(host=host)
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.15, "num_predict": 800}
    )
    raw = response["message"]["content"].strip()

    # Difesa robusta contro markdown nei modelli che lo aggiungono
    if "```" in raw:
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start != -1 and end > start:
            raw = raw[start:end]

    return json.loads(raw)


# =============================================================================
# Funzione principale
# =============================================================================

def evaluate_result(execution_result,
                    workflow_id: str,
                    workflow_name: str,
                    model: str,
                    host: str = "http://localhost:11434",
                    norms_path: str = "norms.yaml",
                    workflow_parameters: dict | None = None) -> EvaluationResult:
    """
    Main function: scientifically evaluates the result of a CloudCompare execution.

    Args:
        execution_result   : ExecutionResult from executor module
        workflow_id        : e.g. "WF-01"
        workflow_name      : e.g. "Multi-temporal C2C comparison"
        model              : Ollama model name
        host               : Ollama server URL
        norms_path         : path to norms.yaml
        workflow_parameters: resolved parameters from the workflow call (optional,
                             used to pass threshold context to the evaluator)

    Returns:
        EvaluationResult with structured scientific evaluation
    """
    logger.info(f"Starting evaluation for {workflow_id}")

    # 1. Extract metrics from log
    metrics = extract_metrics_from_log(
        execution_result.stdout,
        workflow_id
    )

    # 2. Load applicable norms
    norms_data    = load_norms(workflow_id, norms_path)
    norms_summary = build_norms_summary(norms_data)

    # 3. Build extra_context from workflow parameters (WF-03 min_density etc.)
    extra_context: dict | None = None
    if workflow_parameters:
        extra_context = {}
        if workflow_id == "WF-03":
            md = workflow_parameters.get("min_density")
            if md is not None:
                extra_context["minimum_acceptable_density_pts_per_m2"] = md
                extra_context["note"] = (
                    "Flag points below this density as non-compliant. "
                    "The density scalar field in the output cloud encodes "
                    "local surface density at each point."
                )
        if workflow_id == "WF-02":
            axis     = workflow_parameters.get("axis", "Z")
            abs_z    = workflow_parameters.get("cut_position_absolute")
            rel_z    = workflow_parameters.get("cut_position")
            z_min    = workflow_parameters.get("z_min_detected")
            thick    = workflow_parameters.get("thickness", 0.05)
            if abs_z is not None:
                extra_context["section_axis"]              = axis
                extra_context["relative_elevation_m"]      = rel_z
                extra_context["absolute_elevation_m"]      = abs_z
                extra_context["floor_reference_m"]         = z_min
                extra_context["slice_thickness_m"]         = thick

    # 4. Build prompt and call LLM
    prompt = build_evaluation_prompt(
        workflow_id      = workflow_id,
        workflow_name    = workflow_name,
        metrics          = metrics,
        norms_summary    = norms_summary,
        execution_time   = execution_result.execution_time_seconds,
        output_files     = execution_result.output_files,
        extra_context    = extra_context
    )

    try:
        evaluation_data = call_evaluator_llm(prompt, model, host)
        logger.info(f"Evaluation completed: {evaluation_data.get('compliance_status')}")
    except Exception as e:
        logger.error(f"Evaluation LLM error: {e}")
        evaluation_data = {
            "compliance_status":    "not_applicable",
            "compliance_label":     "Evaluation unavailable",
            "interpretation":       f"Could not generate automatic evaluation: {str(e)}",
            "recommendations":      ["Verify output files manually."],
            "normative_references": [],
            "confidence":           0.0
        }

    return EvaluationResult(
        workflow_id          = workflow_id,
        compliance_status    = evaluation_data.get("compliance_status", "not_applicable"),
        compliance_label     = evaluation_data.get("compliance_label", "N/A"),
        metrics_extracted    = metrics,
        interpretation       = evaluation_data.get("interpretation", ""),
        recommendations      = evaluation_data.get("recommendations", []),
        normative_references = evaluation_data.get("normative_references", []),
        confidence           = float(evaluation_data.get("confidence", 0.0))
    )
    """
    Funzione principale: valuta scientificamente il risultato di un'esecuzione.

    Args:
        execution_result:  ExecutionResult dal modulo executor
        workflow_id:       es. "WF-01"
        workflow_name:     es. "Confronto multi-temporale C2C"
        model:             nome modello Ollama
        host:              URL server Ollama
        norms_path:        percorso a norms.yaml

    Returns:
        EvaluationResult con valutazione strutturata
    """
    logger.info(f"Avvio valutazione per {workflow_id}")

    # 1. Estrae metriche dal log
    metrics = extract_metrics_from_log(
        execution_result.stdout,
        workflow_id
    )

    # 2. Carica norme applicabili
    norms_data   = load_norms(workflow_id, norms_path)
    norms_summary = build_norms_summary(norms_data)

    # 3. Costruisce il prompt e chiama l'LLM
    prompt = build_evaluation_prompt(
        workflow_id      = workflow_id,
        workflow_name    = workflow_name,
        metrics          = metrics,
        norms_summary    = norms_summary,
        execution_time   = execution_result.execution_time_seconds,
        output_files     = execution_result.output_files
    )

    try:
        evaluation_data = call_evaluator_llm(prompt, model, host)
        logger.info(f"Valutazione completata: {evaluation_data.get('compliance_status')}")
    except Exception as e:
        logger.error(f"Errore valutazione LLM: {e}")
        # Fallback: valutazione minimale senza LLM
        evaluation_data = {
            "compliance_status":    "not_applicable",
            "compliance_label":     "Valutazione non disponibile",
            "interpretation":       f"Impossibile generare la valutazione automatica: {str(e)}",
            "recommendations":      ["Verificare i file di output manualmente."],
            "normative_references": [],
            "confidence":           0.0
        }

    return EvaluationResult(
        workflow_id          = workflow_id,
        compliance_status    = evaluation_data.get("compliance_status", "not_applicable"),
        compliance_label     = evaluation_data.get("compliance_label", "N/A"),
        metrics_extracted    = metrics,
        interpretation       = evaluation_data.get("interpretation", ""),
        recommendations      = evaluation_data.get("recommendations", []),
        normative_references = evaluation_data.get("normative_references", []),
        confidence           = float(evaluation_data.get("confidence", 0.0))
    )
