# =============================================================================
# intent_parser.py — Prompt classification via local LLM (Ollama)
# =============================================================================

import json
import yaml
import ollama
import logging
import re
from pathlib import Path
from typing import Optional

from schemas import WorkflowCall

logger = logging.getLogger(__name__)


def load_registry(registry_path: str = "registry.yaml") -> list[dict]:
    """Loads the workflow registry."""
    with open(registry_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["workflows"]


def build_workflow_summary(workflows: list[dict]) -> str:
    """
    Builds a textual description of the registry to inject into the LLM
    system prompt.

    Only parameters marked llm_visible: true (or without the flag) are
    exposed to the LLM. Technical optimiser parameters (sor_neighbors,
    curvature_min, normal_radius, min_component_size, etc.) are hidden —
    they are handled internally and must not be extracted from the user prompt.
    """
    lines = []
    for wf in workflows:
        lines.append(f"ID: {wf['id']}")
        lines.append(f"Name: {wf['name']}")
        lines.append(f"Description: {wf['description'].strip()}")
        lines.append(f"Keywords: {', '.join(wf['intent_keywords'])}")
        lines.append("Parameters:")
        for p in wf["parameters"]:
            if not p.get("llm_visible", True):
                continue
            req = "REQUIRED" if p["required"] else f"optional (default: {p.get('default', 'N/A')})"
            lines.append(f"  - {p['name']} ({p['type']}, {req}): {p['description']}")
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# Disambiguation rules
# =============================================================================

DISAMBIGUATION_RULES = """
CRITICAL DISAMBIGUATION RULES (apply these before selecting a workflow):

1. COLUMNS vs VERTICAL PLANES (WF-16 vs WF-04):
   - WF-16 ONLY for: column, columns, pillar, pier, colonnade, cylindrical, circular cross-section.
     Italian: colonna, colonne, pilastro, pilastri, pilone, colonnato, fusto.
   - WF-04 for ALL flat vertical surfaces: wall, walls, facade, vertical plane.
     Italian: parete, pareti, muro, muri, facciata, facciate, superficie verticale, superfici verticali.
   - "estrai i muri verticali" -> WF-04  (muri = flat walls, NOT columns)
   - "estrai le pareti" -> WF-04
   - "segmenta le pareti verticali" -> WF-04
   - "estrai le colonne" -> WF-16
   - NEVER choose WF-16 unless the user explicitly mentions cylindrical or circular elements.

2. VAULTS/DOMES vs CURVATURE ANALYSIS (WF-17 vs WF-09):
   - WF-17: extract or segment curved overhead elements (vault, dome, apse, barrel vault, intrados).
   - WF-09: calculate or map curvature as a scalar field (curvature analysis, Gaussian, mean curvature).
   - "estrai/segmenta volta/cupola" -> WF-17.  "calcola curvatura" -> WF-09.

3. DENSITY CHECK vs SUBSAMPLING (WF-03 vs WF-05):
   - WF-03: verify, check, measure density (quality control, gap detection).
   - WF-05: reduce, decimate, thin out, subsample (fewer points needed).

4. BIM VERIFICATION vs C2C COMPARISON (WF-11 vs WF-01):
   - WF-11: involves a mesh or BIM model (C2M, IFC, OBJ, PLY mesh).
   - WF-01: two point clouds from different epochs (C2C, temporal change detection).

5. SECTION vs RASTERISATION (WF-02 vs WF-13):
   - WF-02: thin slice / cross-section at a specific elevation.
   - WF-13: raster grid, DTM, DSM, elevation model, orthophoto.

6. NORMAL MAP vs VERTICAL SEGMENTATION (WF-15 vs WF-04):
   - WF-15: visualise or colour cloud by normal orientation (HSV colour map).
   - WF-04: extract or segment vertical surfaces.
"""


def build_system_prompt(workflow_summary: str) -> str:
    """English system prompt with explicit disambiguation rules."""
    return f"""You are a specialist assistant for 3D point cloud analysis in architectural surveying.

Your sole task is to classify the user's request into one of the available workflows
and extract the necessary parameters from the text.

AVAILABLE WORKFLOWS:
{workflow_summary}

{DISAMBIGUATION_RULES}

INSTRUCTIONS:
1. Read the user's request carefully (Italian or English input is accepted).
2. Apply the disambiguation rules above before selecting the workflow.
3. Select the single most appropriate workflow.
4. Extract all parameters you can identify from the text.
5. Reply EXCLUSIVELY with a valid JSON object. No additional text, no markdown.

RESPONSE FORMAT (JSON only, nothing else):
{{
  "workflow_id": "WF-XX",
  "parameters": {{
    "parameter_name": "value"
  }},
  "confidence": 0.95,
  "raw_intent": "one-sentence summary of what the user wants to do"
}}

If no suitable workflow can be identified:
{{
  "workflow_id": "UNKNOWN",
  "parameters": {{}},
  "confidence": 0.0,
  "raw_intent": "description of why no workflow matched"
}}

RULES:
- Valid JSON only. Zero text before or after.
- Do not invent workflow IDs that do not exist.
- If a file path is not mentioned, omit it (never invent paths).
- Numeric values must be numbers, not strings. Use decimal point (.), not comma.
- Extract only parameters listed for each workflow. Do not invent parameter names.
- Do NOT extract technical optimiser parameters (sor_neighbors, normal_radius,
  curvature_min, dip_min, dip_max, min_component_size, sor_std_ratio) —
  these are managed internally and must never appear in your output.
"""


def sanitise_prompt(user_prompt: str) -> str:
    """
    Pre-processes the user prompt to prevent common JSON parsing failures:
      - Decimal comma → decimal point          (1,5  → 1.5)
      - Escaped quotes in Windows paths        (E:\"dir\" → E:/dir)
      - Backslashes in path strings            (C:\\data → C:/data)
    """
    sanitised = re.sub(r'(\d),(\d)', r'\1.\2', user_prompt)
    sanitised = re.sub(r'\\"', '/', sanitised)
    sanitised = sanitised.replace('\\', '/')

    if sanitised != user_prompt:
        logger.info(f"Prompt sanitised: '{user_prompt[:80]}' -> '{sanitised[:80]}'")

    return sanitised


def call_llm(user_prompt: str, model: str, host: str,
             system_prompt: str) -> str:
    """Calls Ollama and returns the raw response text."""
    client = ollama.Client(host=host)
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt}
        ],
        options={
            "temperature": 0.1,
            "num_predict": 512,
        }
    )
    return response["message"]["content"].strip()


def parse_llm_response(raw_response: str) -> dict:
    """
    Extracts the JSON from the LLM response.
    Strips markdown fences if the model adds them despite instructions.
    """
    text = raw_response
    if "```" in text:
        start = text.find("{")
        end   = text.rfind("}") + 1
        if start != -1 and end > start:
            text = text[start:end]

    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        logger.error(f"LLM returned invalid JSON:\n{raw_response}")
        raise ValueError(f"LLM response not parsable: {e}\nResponse: {raw_response}")


def parse_intent(user_prompt: str,
                 model: str,
                 host: str = "http://localhost:11434",
                 timeout: int = 60,
                 registry_path: str = "registry.yaml") -> WorkflowCall:
    """
    Main function: user prompt -> validated WorkflowCall with id and parameters.

    Args:
        user_prompt:   Free text from the user (Italian or English)
        model:         Ollama model name (e.g. "qwen2.5:7b")
        host:          Ollama server URL
        timeout:       Timeout in seconds
        registry_path: Path to registry.yaml

    Returns:
        Validated WorkflowCall

    Raises:
        ValueError:      workflow not identified or JSON not valid
        ConnectionError: Ollama not reachable
    """
    logger.info(f"Classifying: '{user_prompt[:80]}'")

    clean_prompt     = sanitise_prompt(user_prompt)
    workflows        = load_registry(registry_path)
    workflow_summary = build_workflow_summary(workflows)
    system_prompt    = build_system_prompt(workflow_summary)

    logger.info(f"Calling Ollama — model: {model}")
    raw_response = call_llm(clean_prompt, model, host, system_prompt)
    logger.debug(f"LLM response: {raw_response}")

    parsed = parse_llm_response(raw_response)

    if parsed.get("workflow_id") == "UNKNOWN":
        raise ValueError(
            f"No workflow matched the prompt. "
            f"Detail: {parsed.get('raw_intent', 'N/A')}"
        )

    return WorkflowCall(
        workflow_id = parsed["workflow_id"],
        parameters  = parsed.get("parameters", {}),
        confidence  = parsed.get("confidence"),
        raw_intent  = parsed.get("raw_intent")
    )
