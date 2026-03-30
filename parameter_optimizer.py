# =============================================================================
# parameter_optimizer.py — Ottimizzazione iterativa dei parametri via LLM
#
# Implementa l'Approccio B: loop chiuso tra esecuzione CloudCompare,
# estrazione di metriche proxy e ragionamento semantico dell'LLM per
# proporre parametri migliorati iterazione dopo iterazione.
#
# Pattern architetturale: Reflexion (Shinn et al., 2023) applicato
# a un dominio specialistico (rilievo architettonico 3D).
#
# Flusso per iterazione:
#   1. Costruisci comando con parametri correnti
#   2. Esegui CloudCompare
#   3. Estrai metriche proxy dal log
#   4. LLM valuta metriche vs target → ragionamento → nuovi parametri
#   5. Se converso o max_iter raggiunto → stop
#   6. Ritorna la migliore iterazione trovata
# =============================================================================

import json
import yaml
import logging
import ollama
import copy
from dataclasses import dataclass, field
from typing import Optional, Any

from executor   import execute_command
from cli_builder import build_command, load_workflow_definition, apply_defaults, validate_parameters, build_cli_string
from schemas    import WorkflowCall, ValidationResult

logger = logging.getLogger(__name__)


# =============================================================================
# Strutture dati
# =============================================================================

@dataclass
class OptimizationStep:
    """Dati di una singola iterazione del loop di ottimizzazione."""
    iteration:         int
    parameters:        dict[str, Any]
    command:           str
    raw_metrics:       dict[str, float]
    proxy_value:       Optional[float]
    proxy_status:      str
    llm_reasoning:     str
    llm_decision:      str
    expected_improvement: str
    execution_time:    float
    success:           bool
    output_files:      list[str] = None   # file prodotti in questa iterazione


@dataclass
class OptimizationResult:
    """Risultato completo del loop di ottimizzazione."""
    workflow_id:       str
    optimizable:       bool
    steps:             list[OptimizationStep] = field(default_factory=list)
    best_step_index:   int = 0
    best_parameters:   dict[str, Any] = field(default_factory=dict)
    best_proxy_value:  Optional[float] = None
    converged:         bool = False
    total_iterations:  int = 0
    total_time:        float = 0.0
    improvement_delta: Optional[float] = None  # differenza proxy tra prima e ultima iter
    skip_reason:       Optional[str] = None    # motivo per cui non si e' ottimizzato


# =============================================================================
# Caricamento configurazione proxy
# =============================================================================

def load_proxy_config(workflow_id: str,
                       proxy_path: str = "proxy_metrics.yaml") -> Optional[dict]:
    """Carica la configurazione di ottimizzazione per il workflow."""
    try:
        with open(proxy_path, "r", encoding="utf-8") as f:
            all_cfg = yaml.safe_load(f)
        cfg = all_cfg.get(workflow_id)
        if cfg and cfg.get("optimizable", False):
            return cfg
        return None
    except FileNotFoundError:
        logger.warning("proxy_metrics.yaml non trovato.")
        return None


# =============================================================================
# Estrazione metriche proxy dal log CloudCompare
# =============================================================================

def extract_proxy_metrics(stdout: str,
                           stderr: str,
                           proxy_config: dict,
                           initial_point_count: Optional[int] = None) -> dict[str, float]:
    """
    Estrae le metriche proxy dal log di CloudCompare.
    Integra il parser esistente con logica specifica per le metriche proxy.
    """
    import re
    metrics = {}
    full_log = (stdout + "\n" + stderr).lower()

    # --- Metriche universali da log ---
    patterns = {
        "icp_rms":         [r"final\s+rms\s*[=:]\s*([\d.]+)",
                             r"registration\s+rms\s*[=:]\s*([\d.]+)"],
        "mean_distance":   [r"mean\s+dist(?:ance)?\s*[=:]\s*([\d.]+)"],
        "scalar_mean":     [r"mean\s*=\s*([\d.]+(?:e[+-]?\d+)?)"],
        "scalar_std":      [r"std\.?\s*(?:dev\.?)?\s*[=:]\s*([\d.]+(?:e[+-]?\d+)?)",
                             r"sigma\s*=\s*([\d.]+(?:e[+-]?\d+)?)"],
        "scalar_min":      [r"min\s*=\s*([\d.]+(?:e[+-]?\d+)?)"],
        "scalar_max":      [r"max\s*=\s*([\d.]+(?:e[+-]?\d+)?)"],
    }

    for metric, pats in patterns.items():
        for pat in pats:
            m = re.search(pat, full_log)
            if m:
                try:
                    metrics[metric] = float(m.group(1))
                    break
                except ValueError:
                    pass

    # --- Conteggi punti ---
    loaded_counts = re.findall(
        r"(?:loading|loaded)[^\n]*?(\d{3,})\s+points?",
        full_log
    )
    saved_counts = re.findall(
        r"(?:saving|saved|written)[^\n]*?(\d{3,})\s+points?",
        full_log
    )
    # Cerca anche pattern "N points" generico
    all_point_counts = re.findall(r"(\d{3,})\s+points?", full_log)

    if loaded_counts:
        metrics["input_points"] = float(loaded_counts[0])
    elif all_point_counts:
        metrics["input_points"] = float(all_point_counts[0])

    if saved_counts:
        metrics["output_points"] = float(saved_counts[-1])
    elif len(all_point_counts) >= 2:
        metrics["output_points"] = float(all_point_counts[-1])

    # Se abbiamo il conteggio iniziale dall'esterno, usalo come riferimento
    if initial_point_count and "input_points" not in metrics:
        metrics["input_points"] = float(initial_point_count)

    # --- Calcolo metriche derivate ---
    inp = metrics.get("input_points", 0)
    out = metrics.get("output_points", 0)

    if inp > 0 and out > 0:
        metrics["output_point_ratio"]   = out / inp
        metrics["reduction_ratio"]      = 1.0 - (out / inp)
        removed = inp - out
        if removed > 0:
            metrics["removed_points_ratio"] = removed / inp

    logger.debug(f"Metriche proxy estratte: {metrics}")
    return metrics


def compute_proxy_value(metrics: dict[str, float],
                         proxy_config: dict) -> tuple[Optional[float], str]:
    """
    Calcola il valore della metrica proxy primaria e il suo status.
    Returns: (valore, status)
    status: "target" | "too_low" | "too_high" | "unknown"
    """
    primary = proxy_config["proxy_metric"]["primary"]
    metric_name = primary["name"]
    target_type = primary["target"]

    value = metrics.get(metric_name)
    if value is None:
        return None, "unknown"

    if target_type == "minimize":
        ideal_max = primary.get("ideal_max", float("inf"))
        if value <= ideal_max:
            return value, "target"
        else:
            return value, "too_high"

    elif target_type == "maximize":
        # Non c'è un massimo assoluto, restituisce il valore
        return value, "target"

    elif target_type == "range":
        lo = primary.get("min", 0.0)
        hi = primary.get("max", 1.0)
        if lo <= value <= hi:
            return value, "target"
        elif value < lo:
            return value, "too_low"
        else:
            return value, "too_high"

    return value, "unknown"


# =============================================================================
# Prompt LLM per il ragionamento di ottimizzazione
# =============================================================================

def build_optimization_prompt(workflow_id: str,
                                workflow_name: str,
                                proxy_config: dict,
                                current_params: dict,
                                current_metrics: dict,
                                proxy_value: Optional[float],
                                proxy_status: str,
                                iteration: int,
                                history: list[OptimizationStep]) -> str:
    """
    Costruisce il prompt per il ragionamento di ottimizzazione.
    Il prompt contestualizza ogni iterazione nella storia completa.
    """
    primary = proxy_config["proxy_metric"]["primary"]
    opt_params = proxy_config["optimizable_parameters"]
    rationale  = proxy_config.get("scientific_rationale", "")

    # Format previous history
    history_text = ""
    if history:
        history_text = "\nHISTORY OF PREVIOUS ITERATIONS:\n"
        for step in history:
            history_text += (
                f"  Iteration {step.iteration}: "
                f"parameters={step.parameters}, "
                f"proxy metric={step.proxy_value} ({step.proxy_status})\n"
                f"  Reasoning: {step.llm_reasoning}\n\n"
            )

    # Target description
    target_desc = ""
    t = primary["target"]
    if t == "minimize":
        target_desc = f"minimise (ideal: < {primary.get('ideal_max', 'N/A')} {primary.get('unit', '')})"
    elif t == "maximize":
        target_desc = "maximise (higher = better discriminability)"
    elif t == "range":
        target_desc = f"bring into range [{primary.get('min')} – {primary.get('max')}] {primary.get('unit', '')}"

    # Parametri ottimizzabili con range
    params_text = "\n".join(
        f"  - {p['name']} (range: {p['range'][0]}-{p['range'][1]}, "
        f"step suggerito: {p['step']}): {p['initial_hint']}"
        for p in opt_params
    )

    metrics_text = "\n".join(
        f"  {k}: {v:.6f}" for k, v in current_metrics.items()
    ) if current_metrics else "  Nessuna metrica disponibile"

    return f"""You are an expert in 3D point cloud analysis for architectural surveying (ICAR/17 domain).
You are optimising the parameters of workflow {workflow_id} — {workflow_name}.

SCIENTIFIC RATIONALE:
{rationale}

CURRENT ITERATION: {iteration}
PARAMETERS IN USE:
{json.dumps(current_params, indent=2)}

METRICS EXTRACTED FROM CLOUDCOMPARE LOG:
{metrics_text}

PRIMARY PROXY METRIC: {primary['description']}
  Current value : {proxy_value if proxy_value is not None else 'not available'}
  Status        : {proxy_status}
  Objective     : {target_desc}

TUNEABLE PARAMETERS:
{params_text}
{history_text}
Analyse the situation and propose the optimal parameters for the next iteration.
If the current parameters already produce an acceptable result, declare convergence.

Reply EXCLUSIVELY with valid JSON in the following format:
{{
  "reasoning": "detailed scientific reasoning in English (2–4 sentences). Cite numeric values. Explain why the proposed change is expected to improve the metric.",
  "next_parameters": {{
    "parameter_name": numeric_value
  }},
  "converged": false,
  "confidence": 0.80,
  "expected_improvement": "brief description of the expected change in the proxy metric"
}}

RULES:
- "next_parameters" must contain ONLY the parameters to change (not all of them).
- Values must be within the specified range for each parameter.
- If proxy_status is "target", declare convergence (converged: true).
- If the metric is "unknown" (not available), reason from typical parameter values for this domain.
- Reply ONLY with JSON. Zero text before or after.
"""


# =============================================================================
# Chiamata LLM per il ragionamento
# =============================================================================

def call_optimizer_llm(prompt: str,
                        model: str,
                        host: str) -> dict:
    """Chiama Ollama e parsa la risposta JSON."""
    client = ollama.Client(host=host)
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.15, "num_predict": 600}
    )
    raw = response["message"]["content"].strip()

    # Strip markdown fences
    if "```" in raw:
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start != -1 and end > start:
            raw = raw[start:end]

    return json.loads(raw)


# =============================================================================
# Costruzione comando con parametri custom
# =============================================================================

def build_command_with_params(workflow_id: str,
                               base_params: dict,
                               override_params: dict,
                               cc_executable: str,
                               output_dir: str,
                               registry_path: str = "registry.yaml") -> tuple[str, dict]:
    """
    Costruisce il comando CLI con parametri base + override.
    Ritorna (command_string, resolved_params).
    """
    workflow_def = load_workflow_definition(workflow_id, registry_path)
    merged = copy.deepcopy(base_params)
    merged.update(override_params)
    resolved = apply_defaults(merged, workflow_def)
    validation = validate_parameters(resolved, workflow_def)

    if not validation.is_valid:
        raise ValueError(
            f"Parametri non validi: {validation.missing_required} / {validation.invalid_parameters}"
        )

    command = build_cli_string(validation, workflow_def, cc_executable, output_dir)
    return command, validation.resolved_parameters


# =============================================================================
# Selezione della migliore iterazione
# =============================================================================

def select_best_step(steps: list[OptimizationStep],
                      proxy_config: dict) -> int:
    """
    Seleziona l'indice del passo con il miglior risultato.
    Priorita': 1) status "target", 2) migliore valore numerico
    """
    if not steps:
        return 0

    target_type = proxy_config["proxy_metric"]["primary"]["target"]

    # Prima cerca step "target"
    target_steps = [(i, s) for i, s in enumerate(steps) if s.proxy_status == "target"]
    if target_steps:
        if target_type == "minimize":
            return min(target_steps, key=lambda x: x[1].proxy_value or float("inf"))[0]
        elif target_type == "maximize":
            return max(target_steps, key=lambda x: x[1].proxy_value or 0.0)[0]
        elif target_type == "range":
            # Prendi il primo che è nel range
            return target_steps[0][0]

    # Fallback: scegli il "meno lontano" dal target
    valid_steps = [(i, s) for i, s in enumerate(steps)
                   if s.proxy_value is not None and s.success]
    if not valid_steps:
        return len(steps) - 1

    primary = proxy_config["proxy_metric"]["primary"]
    if target_type == "minimize":
        return min(valid_steps, key=lambda x: x[1].proxy_value)[0]
    elif target_type == "maximize":
        return max(valid_steps, key=lambda x: x[1].proxy_value)[0]
    elif target_type == "range":
        lo, hi = primary.get("min", 0), primary.get("max", 1)
        mid = (lo + hi) / 2
        return min(valid_steps, key=lambda x: abs((x[1].proxy_value or 0) - mid))[0]

    return len(steps) - 1


# =============================================================================
# Funzione principale
# =============================================================================

def optimize_parameters(workflow_call: WorkflowCall,
                         base_validation: ValidationResult,
                         cc_executable: str,
                         output_dir: str,
                         model: str,
                         host: str,
                         registry_path: str = "registry.yaml",
                         proxy_path: str = "proxy_metrics.yaml") -> OptimizationResult:
    """
    Esegue il loop di ottimizzazione per un workflow.

    Args:
        workflow_call:     WorkflowCall con intenzione e parametri iniziali
        base_validation:   ValidationResult con parametri risolti (da build_command)
        cc_executable:     Path a CloudCompare
        output_dir:        Directory di output
        model:             Modello Ollama
        host:              URL server Ollama
        registry_path:     Path registry.yaml
        proxy_path:        Path proxy_metrics.yaml

    Returns:
        OptimizationResult con storia completa e migliori parametri
    """
    import time as _time

    wf_id = workflow_call.workflow_id
    logger.info(f"Avvio ottimizzazione parametri per {wf_id}")

    # Carica configurazione proxy
    proxy_config = load_proxy_config(wf_id, proxy_path)
    if proxy_config is None:
        logger.info(f"{wf_id}: non ottimizzabile (no proxy config)")
        return OptimizationResult(
            workflow_id=wf_id, optimizable=False,
            best_parameters=base_validation.resolved_parameters,
            skip_reason="Workflow non configurato per l'ottimizzazione (WF-02/11/13/14/15)."
        )

    # Recupera il nome del workflow
    try:
        wf_def = load_workflow_definition(wf_id, registry_path)
        wf_name = wf_def.get("name", wf_id)
    except Exception:
        wf_name = wf_id

    max_iter      = proxy_config.get("max_iterations", 3)
    base_params   = copy.deepcopy(base_validation.resolved_parameters)
    current_params = copy.deepcopy(base_params)
    steps: list[OptimizationStep] = []
    total_start = _time.time()

    for iteration in range(1, max_iter + 1):
        logger.info(f"Iterazione {iteration}/{max_iter} — params: {current_params}")

        # --- Build + Execute ---
        try:
            command, resolved = build_command_with_params(
                workflow_id    = wf_id,
                base_params    = base_params,
                override_params= {k: v for k, v in current_params.items()
                                   if k in base_params},
                cc_executable  = cc_executable,
                output_dir     = output_dir,
                registry_path  = registry_path
            )
        except Exception as e:
            logger.error(f"Errore build comando iter {iteration}: {e}")
            break

        exec_result = execute_command(command, wf_id, output_dir)

        # Applica keep_largest_file subito dopo ogni esecuzione per limitare
        # la proliferazione di file dalle iterazioni intermedie
        from executor import keep_largest_file
        if exec_result.success and exec_result.output_files:
            exec_result.output_files = keep_largest_file(
                exec_result.output_files, wf_id
            )

        # --- Estrai metriche proxy ---
        raw_metrics = extract_proxy_metrics(
            exec_result.stdout,
            exec_result.stderr,
            proxy_config
        )

        proxy_value, proxy_status = compute_proxy_value(raw_metrics, proxy_config)

        # --- LLM reasoning ---
        try:
            prompt = build_optimization_prompt(
                workflow_id    = wf_id,
                workflow_name  = wf_name,
                proxy_config   = proxy_config,
                current_params = {k: v for k, v in current_params.items()
                                   if k in [p["name"] for p in
                                            proxy_config["optimizable_parameters"]]},
                current_metrics= raw_metrics,
                proxy_value    = proxy_value,
                proxy_status   = proxy_status,
                iteration      = iteration,
                history        = steps
            )
            llm_resp = call_optimizer_llm(prompt, model, host)
            reasoning     = llm_resp.get("reasoning", "Nessun ragionamento disponibile.")
            next_params   = llm_resp.get("next_parameters", {})
            converged     = llm_resp.get("converged", False)
            confidence    = float(llm_resp.get("confidence", 0.5))
            expected_impr = llm_resp.get("expected_improvement", "")
            llm_decision  = "converged" if converged else "continue"

        except Exception as e:
            logger.error(f"Errore LLM iter {iteration}: {e}")
            reasoning     = f"Errore LLM: {e}"
            next_params   = {}
            converged     = True   # stop sicuro se LLM fallisce
            llm_decision  = "stop"
            expected_impr = ""

        # --- Registra step ---
        step = OptimizationStep(
            iteration            = iteration,
            parameters           = copy.deepcopy(current_params),
            command              = command,
            raw_metrics          = raw_metrics,
            proxy_value          = proxy_value,
            proxy_status         = proxy_status,
            llm_reasoning        = reasoning,
            llm_decision         = llm_decision,
            expected_improvement = expected_impr,
            execution_time       = exec_result.execution_time_seconds,
            success              = exec_result.success,
            output_files         = list(exec_result.output_files),
        )
        steps.append(step)
        logger.info(f"Step {iteration}: proxy={proxy_value} ({proxy_status}), "
                    f"decision={llm_decision}")

        # --- Stop se convergenza o ultima iterazione ---
        if converged or proxy_status == "target":
            logger.info(f"Convergenza raggiunta a iterazione {iteration}")
            break

        if iteration < max_iter and next_params:
            # Applica parametri proposti per prossima iterazione
            for pname, pval in next_params.items():
                if pname in current_params:
                    # Clamp al range definito
                    param_cfg = next(
                        (p for p in proxy_config["optimizable_parameters"]
                         if p["name"] == pname), None
                    )
                    if param_cfg:
                        lo, hi = param_cfg["range"]
                        if param_cfg["type"] == "int":
                            pval = int(max(lo, min(hi, round(pval))))
                        else:
                            pval = float(max(lo, min(hi, pval)))
                    current_params[pname] = pval

    # --- Selezione del miglior step ---
    best_idx  = select_best_step(steps, proxy_config)
    best_step = steps[best_idx] if steps else None

    # --- Pulizia file delle iterazioni non-vincenti ---
    # Ogni iterazione ha prodotto file di output nel output_dir.
    # Teniamo solo quelli dell'iterazione migliore; gli altri vengono eliminati.
    from pathlib import Path as _Path
    for i, step in enumerate(steps):
        if i == best_idx:
            continue
        for fpath in step.output_files if hasattr(step, 'output_files') else []:
            try:
                p = _Path(fpath)
                if p.exists():
                    p.unlink()
                    logger.info(f"Optimizer cleanup iter {step.iteration}: eliminato '{p.name}'")
            except Exception as _e:
                logger.debug(f"Optimizer cleanup: impossibile eliminare '{fpath}': {_e}")

    # Calcola miglioramento complessivo
    improvement_delta = None
    if len(steps) >= 2 and steps[0].proxy_value and best_step.proxy_value:
        improvement_delta = best_step.proxy_value - steps[0].proxy_value

    total_time = round(_time.time() - total_start, 2)

    return OptimizationResult(
        workflow_id       = wf_id,
        optimizable       = True,
        steps             = steps,
        best_step_index   = best_idx,
        best_parameters   = best_step.parameters if best_step else base_params,
        best_proxy_value  = best_step.proxy_value if best_step else None,
        converged         = any(s.llm_decision == "converged" for s in steps)
                           or (best_step.proxy_status == "target" if best_step else False),
        total_iterations  = len(steps),
        total_time        = total_time,
        improvement_delta = improvement_delta
    )
