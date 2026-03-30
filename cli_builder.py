# =============================================================================
# cli_builder.py — Costruzione della stringa CLI per CloudCompare
# Logica puramente deterministica: nessuna AI in questo modulo.
# =============================================================================

import re
import sys
import subprocess
import yaml
import logging
from pathlib import Path
from typing import Any

# Import diretto — tutti i file sono nella stessa cartella
from schemas import (WorkflowCall, ValidationResult,
                     validate_path_parameter,
                     validate_float_parameter,
                     validate_string_choice)

logger = logging.getLogger(__name__)


def load_workflow_definition(workflow_id: str,
                              registry_path: str = "registry.yaml") -> dict:
    """Carica la definizione di un workflow dal registry."""
    with open(registry_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    for wf in data["workflows"]:
        if wf["id"] == workflow_id:
            return wf
    raise KeyError(f"Workflow '{workflow_id}' non trovato nel registry.")


def apply_defaults(parameters: dict[str, Any],
                   workflow_def: dict) -> dict[str, Any]:
    """Integra i parametri forniti con i default del registry."""
    resolved = dict(parameters)
    for param_def in workflow_def["parameters"]:
        name = param_def["name"]
        if name not in resolved and not param_def["required"]:
            default = param_def.get("default")
            if default is not None:
                resolved[name] = default
                logger.debug(f"Default applicato: {name} = {default}")
    return resolved


# ---------------------------------------------------------------------------
# Tabella degli alias: nomi alternativi che l'LLM può usare → nome canonico
# ---------------------------------------------------------------------------
_PARAM_ALIASES: dict[str, str] = {
    # WF-02 cut_position
    "quota":         "cut_position",
    "elevation":     "cut_position",
    "altezza":       "cut_position",
    "height":        "cut_position",
    "z":             "cut_position",
    "cut_height":    "cut_position",
    "position":      "cut_position",
    # WF-02 thickness
    "spessore":      "thickness",
    "tolerance":     "thickness",
    "tolleranza":    "thickness",
    # WF-05 spatial_step
    "step":          "spatial_step",
    "passo":         "spatial_step",
    "resolution":    "spatial_step",
    "risoluzione":   "spatial_step",
    # WF-08 roughness_radius
    "radius":        "roughness_radius",
    "raggio":        "roughness_radius",
    # radii generici (fallback)
    "raggio_celle":  "density_radius",
    # soglie distanza
    "threshold":     "filter_threshold",
    "soglia":        "filter_threshold",
    "distance":      "max_distance",
    "distanza":      "max_distance",
    # nuvole
    "cloud":         "cloud_input",
    "nuvola":        "cloud_input",
    "input":         "cloud_input",
    "file":          "cloud_input",
    "reference":     "cloud_reference",
    "riferimento":   "cloud_reference",
}

# Fattori di conversione per le unità di misura → metri
_UNIT_FACTORS: dict[str, float] = {
    "mm":  0.001,
    "cm":  0.01,
    "dm":  0.1,
    "m":   1.0,
    "km":  1000.0,
}


def _strip_unit(value: Any) -> Any:
    """
    Se value è una stringa numerica con unità (es. '1.5m', '5cm', '0.05'),
    la converte nel valore float in metri.
    Se non è una stringa con unità riconoscibile, restituisce value invariato.
    """
    if not isinstance(value, str):
        return value

    import re
    m = re.fullmatch(r'\s*([+-]?\d+(?:[.,]\d+)?)\s*([a-zA-Z]*)\s*', value.strip())
    if not m:
        return value

    num_str  = m.group(1).replace(',', '.')
    unit_str = m.group(2).lower()

    try:
        num = float(num_str)
    except ValueError:
        return value

    factor = _UNIT_FACTORS.get(unit_str, None)
    if factor is None and unit_str == '':
        # Numero puro senza unità
        return num
    if factor is not None:
        return num * factor

    # Unità non riconosciuta — restituisce il numero grezzo e logga
    logger.debug(f"Unità non riconosciuta '{unit_str}' per valore '{value}' — usato {num}")
    return num


def coerce_parameters(parameters: dict[str, Any],
                       workflow_def: dict) -> dict[str, Any]:
    """
    Normalizza i parametri estratti dall'LLM prima della validazione:
      1. Mappa alias → nome canonico  (es. "quota" → "cut_position")
      2. Rimuove unità dai valori numerici  (es. "1.5m" → 1.5, "5cm" → 0.05)
      3. Rimuove eventuali chiavi non previste dal registry
    """
    # Nomi canonici attesi per questo workflow
    canonical = {p["name"] for p in workflow_def["parameters"]}

    coerced: dict[str, Any] = {}

    for key, val in parameters.items():
        canonical_key = key

        # 1. Risolvi alias se la chiave non è già canonica
        if key not in canonical:
            mapped = _PARAM_ALIASES.get(key.lower())
            if mapped and mapped in canonical:
                logger.info(f"Alias LLM risolto: '{key}' → '{mapped}'")
                canonical_key = mapped
            else:
                # Chiave sconosciuta — scartata silenziosamente
                logger.debug(f"Parametro '{key}' non previsto dal registry, ignorato.")
                continue

        # 2. Rimuovi unità dal valore
        coerced[canonical_key] = _strip_unit(val)

    return coerced


def validate_parameters(parameters: dict[str, Any],
                         workflow_def: dict) -> ValidationResult:
    """Valida i parametri contro le definizioni del registry."""
    missing_required = []
    invalid_parameters = []
    warnings = []

    for param_def in workflow_def["parameters"]:
        name     = param_def["name"]
        ptype    = param_def["type"]
        required = param_def["required"]
        value    = parameters.get(name)

        if required and value is None:
            missing_required.append(name)
            continue

        if value is None:
            continue

        if ptype == "path":
            valid, msg = validate_path_parameter(value, name)
            if not valid:
                invalid_parameters.append(f"{name}: {msg}")

        elif ptype == "float":
            valid, msg = validate_float_parameter(value, name, min_val=0.0)
            if not valid:
                invalid_parameters.append(f"{name}: {msg}")
            else:
                parameters[name] = float(value)

        elif ptype == "int":
            try:
                parameters[name] = int(value)
            except (TypeError, ValueError):
                invalid_parameters.append(
                    f"{name}: deve essere un intero, ricevuto '{value}'.")

        elif ptype == "string":
            allowed = param_def.get("allowed_values")
            if allowed:
                valid, msg = validate_string_choice(value, name, allowed)
                if not valid:
                    invalid_parameters.append(f"{name}: {msg}")
                else:
                    parameters[name] = str(value).upper()

    is_valid = len(missing_required) == 0 and len(invalid_parameters) == 0

    return ValidationResult(
        is_valid=is_valid,
        workflow_id=workflow_def["id"],
        resolved_parameters=parameters,
        missing_required=missing_required,
        invalid_parameters=invalid_parameters,
        warnings=warnings
    )


def resolve_input_paths(parameters: dict[str, Any],
                         workflow_def: dict) -> dict[str, Any]:
    """
    Converte i parametri di tipo 'path' da percorsi relativi ad assoluti.

    Strategia di ricerca (in ordine):
      1. Il path è già assoluto → usato così com'è
      2. Esiste nella CWD dell'applicazione → convertito in assoluto
      3. Esiste nella cartella padre della CWD → convertito in assoluto
      4. Non trovato → passato invariato (CloudCompare darà errore chiaro)
    """
    import os
    cwd = Path(os.getcwd())
    resolved = dict(parameters)

    for param_def in workflow_def["parameters"]:
        if param_def["type"] != "path":
            continue
        name  = param_def["name"]
        value = resolved.get(name)
        if not value:
            continue

        p = Path(str(value))
        if p.is_absolute():
            continue                             # già assoluto — ok

        # Cerca nelle directory candidate
        candidates = [
            cwd / p,
            cwd.parent / p,
        ]
        for candidate in candidates:
            if candidate.exists():
                resolved[name] = str(candidate.resolve())
                logger.info(f"Path relativo risolto: '{value}' → '{resolved[name]}'")
                break
        else:
            logger.warning(
                f"File '{value}' non trovato come path relativo. "
                f"Passato invariato — CloudCompare cercherà nella sua CWD."
            )

    return resolved


def probe_z_min(cloud_path: str, cc_executable: str,
                axis: str = "Z") -> float | None:
    """
    Restituisce il valore minimo lungo l'asse richiesto (X, Y o Z).

    Strategia a due livelli:

    1. FAST PATH — header LAS/LAZ (laspy)
       Per .las e .laz il formato LAS richiede che l'header contenga
       x_min/y_min/z_min. Lettura O(1), nessun caricamento dei punti,
       nessuna dipendenza da CloudCompare.

    2. FALLBACK — CloudCompare log parser
       Per formati non-LAS (E57, PLY, ecc.) si esegue CloudCompare
       SENZA -SILENT: CC stampa il bounding box solo in modalità verbosa.

    Args:
        cloud_path   : percorso assoluto al file nuvola
        cc_executable: percorso all'eseguibile CloudCompare
        axis         : "X", "Y" o "Z" (case-insensitive)

    Returns:
        float : valore minimo lungo l'asse (stessa unità del file)
        None  : se la lettura fallisce (il chiamante usa Z assoluto)
    """
    axis     = axis.upper()
    axis_idx = {"X": 0, "Y": 1, "Z": 2}.get(axis, 2)

    # ── FAST PATH: header LAS/LAZ via laspy ──────────────────────────────
    ext = Path(cloud_path).suffix.lower()
    if ext in (".las", ".laz"):
        try:
            import laspy
            with laspy.open(cloud_path) as lf:
                # LAS spec garantisce header.mins = [x_min, y_min, z_min]
                v = float(lf.header.mins[axis_idx])
            logger.info(f"probe_axis_min({axis}) → {v:.4f} m  (laspy header)")
            return v
        except ImportError:
            logger.warning(
                "probe_axis_min: laspy non installato. "
                "Esegui 'pip install laspy[lazrs]'. Provo con CloudCompare..."
            )
        except Exception as e:
            logger.warning(
                f"probe_axis_min: laspy header read fallita ({e}). "
                f"Provo con CloudCompare..."
            )

    # ── FALLBACK: CloudCompare senza -SILENT ────────────────────────────
    # IMPORTANTE: omettere -SILENT — CC stampa il bounding box solo
    # in modalità verbosa. Con -SILENT l'output è vuoto.
    try:
        cmd = f'"{cc_executable}" -O "{cloud_path}"'

        kwargs: dict = dict(
            args           = cmd,
            shell          = True,
            capture_output = True,
            text           = True,
            timeout        = 60,
        )
        if sys.platform == "win32":
            si             = subprocess.STARTUPINFO()
            si.dwFlags    |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["startupinfo"]   = si
            kwargs["creationflags"] = (subprocess.CREATE_NO_WINDOW |
                                       subprocess.DETACHED_PROCESS)

        result = subprocess.run(**kwargs)
        output = result.stdout + result.stderr

        logger.debug(f"probe_axis_min({axis}) CC output:\n{output[:2000]}")

        # Format 1: "Zmin = -0.342" / "Y min: 0.12"
        m = re.search(
            rf'{axis}\s*min\s*[=:]\s*([+-]?\d+(?:\.\d+)?)',
            output, re.IGNORECASE)
        if m:
            v = float(m.group(1))
            logger.info(f"probe_axis_min({axis}) → {v:.4f} m  (CC: Amin=)")
            return v

        # Format 2: "min: (-1.23, -4.56, 0.089)"
        m = re.search(
            r'[Mm]in\s*[:(]\s*\(?\s*'
            r'([+-]?\d+(?:\.\d+)?)\s*,\s*'
            r'([+-]?\d+(?:\.\d+)?)\s*,\s*'
            r'([+-]?\d+(?:\.\d+)?)',
            output)
        if m:
            vals = [float(m.group(1)), float(m.group(2)), float(m.group(3))]
            v = vals[axis_idx]
            logger.info(f"probe_axis_min({axis}) → {v:.4f} m  (CC: min:(x,y,z))")
            return v

        # Format 3: "Bounding box: x y z - X Y Z"
        m = re.search(
            r'[Bb]ounding\s+box[^:]*:\s*'
            r'([+-]?\d+(?:\.\d+)?)\s+'
            r'([+-]?\d+(?:\.\d+)?)\s+'
            r'([+-]?\d+(?:\.\d+)?)',
            output, re.DOTALL)
        if m:
            vals = [float(m.group(1)), float(m.group(2)), float(m.group(3))]
            v = vals[axis_idx]
            logger.info(f"probe_axis_min({axis}) → {v:.4f} m  (CC: bounding box)")
            return v

        # Format 4: "z in [-0.341, 4.210]"
        m = re.search(
            rf'{axis}\s*(?:in|:)\s*\[\s*([+-]?\d+(?:\.\d+)?)',
            output, re.IGNORECASE)
        if m:
            v = float(m.group(1))
            logger.info(f"probe_axis_min({axis}) → {v:.4f} m  (CC: A in [min,max])")
            return v

        logger.warning(
            f"probe_axis_min({axis}): output CC non parsabile. "
            f"cut_position verrà usato come coordinata assoluta."
        )
        return None

    except Exception as e:
        logger.warning(f"probe_axis_min({axis}) fallita: {e}. Modalità assoluta.")
        return None


def compute_derived_parameters(workflow_id: str,
                                parameters: dict[str, Any],
                                cc_executable: str = "") -> dict[str, Any]:
    """
    Calcola i parametri derivati necessari ai template CLI di alcuni workflow.
    Viene chiamato DOPO la validazione, prima dell'interpolazione del template.

    WF-02 — Estrazione sezione:
      La quota fornita dall'utente è RELATIVA al punto più basso della nuvola
      lungo l'asse di taglio (default Z). Il sistema:
        1. Esegue una pre-lettura veloce della nuvola via CloudCompare
           per ricavare il minimo assoluto lungo l'asse scelto.
        2. Calcola coord_absolute = cut_position + axis_min
        3. Costruisce cut_min / cut_max attorno a coord_absolute ± thickness/2
      Se la pre-lettura fallisce, cut_position viene usata come valore assoluto.
    """
    params = dict(parameters)

    if workflow_id == "WF-02":
        cut_pos_relative = float(params.get("cut_position", 0.0))
        thickness        = float(params.get("thickness", 0.05))
        axis             = str(params.get("axis", "Z")).upper()
        half             = thickness / 2.0

        # ── Prova a leggere il minimo dalla nuvola lungo l'asse scelto ──
        axis_min   = None
        cloud_path = params.get("cloud_input", "")

        if cc_executable and cloud_path:
            axis_min = probe_z_min(cloud_path, cc_executable, axis=axis)

        if axis_min is not None:
            cut_pos_absolute = round(cut_pos_relative + axis_min, 6)
            params["z_min_detected"] = round(axis_min, 4)
            params["cut_position_absolute"] = cut_pos_absolute
            logger.info(
                f"WF-02 quota relativa ({axis}): {cut_pos_relative} m  "
                f"{axis}_min={axis_min:.4f} m  →  abs={cut_pos_absolute:.4f} m"
            )
        else:
            # Fallback: tratta cut_position come coordinata assoluta
            cut_pos_absolute = cut_pos_relative
            params["z_min_detected"] = None
            logger.warning(
                f"WF-02: Z_min non disponibile — "
                f"cut_position={cut_pos_relative} usato come Z assoluto."
            )

        params["cut_min"] = round(cut_pos_absolute - half, 6)
        params["cut_max"] = round(cut_pos_absolute + half, 6)
        logger.debug(
            f"WF-02 cut_min={params['cut_min']}, cut_max={params['cut_max']}"
        )

    return params


def build_cli_string(validation_result: ValidationResult,
                      workflow_def: dict,
                      cc_executable: str,
                      output_dir: str) -> str:
    """
    Assembla la stringa CLI completa per CloudCompare
    interpolando i parametri validati nel template del registry.
    """
    # Calcola eventuali parametri derivati (es. cut_min/cut_max per WF-02)
    params = compute_derived_parameters(
        workflow_def["id"],
        validation_result.resolved_parameters,
        cc_executable
    )
    template_parts = workflow_def["cli_template"]

    resolved_parts = []
    for part in template_parts:
        try:
            resolved_parts.append(part.format(**params))
        except KeyError as e:
            raise ValueError(f"Parametro mancante nel template: {e}")

    # Aggiunge la working directory per indirizzare l'output
    # -WORKING_DIR non è riconosciuto da CloudCompare CLI.
    # La directory di output è gestita tramite cwd= nel subprocess (executor.py).
    command_parts = [f'"{cc_executable}"'] + resolved_parts

    full_command = " ".join(command_parts)
    logger.info(f"Comando CLI: {full_command}")
    return full_command


def build_command(workflow_call: WorkflowCall,
                   cc_executable: str,
                   output_dir: str,
                   registry_path: str = "registry.yaml") -> tuple[str, ValidationResult]:
    """
    Funzione principale: WorkflowCall → stringa CLI pronta.

    Returns:
        (command_string, validation_result)
        Se validation_result.is_valid è False, command_string è "".
    """
    workflow_def    = load_workflow_definition(workflow_call.workflow_id, registry_path)
    coerced_params  = coerce_parameters(workflow_call.parameters, workflow_def)
    resolved_params = apply_defaults(coerced_params, workflow_def)
    resolved_params = resolve_input_paths(resolved_params, workflow_def)
    validation      = validate_parameters(resolved_params, workflow_def)

    if not validation.is_valid:
        logger.warning(
            f"Validazione fallita — mancanti: {validation.missing_required}, "
            f"invalidi: {validation.invalid_parameters}"
        )
        return "", validation

    command = build_cli_string(validation, workflow_def, cc_executable, output_dir)
    return command, validation
