# =============================================================================
# schemas.py — Modelli Pydantic per la validazione dei parametri
# =============================================================================

from pydantic import BaseModel, field_validator
from typing import Any, Optional
from pathlib import Path


class WorkflowCall(BaseModel):
    """Rappresenta la risposta strutturata dell'LLM."""
    workflow_id: str
    parameters: dict[str, Any]
    confidence: Optional[float] = None
    raw_intent: Optional[str] = None

    @field_validator("workflow_id")
    @classmethod
    def workflow_id_must_be_valid(cls, v: str) -> str:
        valid_ids = {f"WF-{str(i).zfill(2)}" for i in range(1, 18)}
        if v not in valid_ids:
            raise ValueError(f"workflow_id '{v}' non riconosciuto. Validi: {valid_ids}")
        return v


class ValidationResult(BaseModel):
    """Risultato della validazione parametri."""
    is_valid: bool
    workflow_id: str
    resolved_parameters: dict[str, Any]
    missing_required: list[str]
    invalid_parameters: list[str]
    warnings: list[str]


class ExecutionResult(BaseModel):
    """Risultato dell'esecuzione CloudCompare."""
    success: bool
    workflow_id: str
    command_executed: str
    output_files: list[str]
    stdout: str
    stderr: str
    execution_time_seconds: float
    error_message: Optional[str] = None


# =============================================================================
# Funzioni di validazione per tipo
# =============================================================================

def validate_path_parameter(value: Any, param_name: str) -> tuple[bool, str]:
    """
    Valida che il parametro path sia una stringa non vuota.
    NON verifica l'esistenza del file — CloudCompare viene eseguito
    sulla macchina dell'utente con i suoi path; il controllo di esistenza
    avviene a runtime nel subprocess, non qui.
    """
    if not value:
        return False, f"Il parametro '{param_name}' è obbligatorio ma non fornito."
    if not isinstance(value, (str, Path)):
        return False, f"'{param_name}' deve essere un percorso file, ricevuto: '{value}'."
    return True, ""


def validate_float_parameter(value: Any, param_name: str,
                              min_val: float = None) -> tuple[bool, str]:
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return False, f"'{param_name}' deve essere un numero decimale, ricevuto: '{value}'."
    if min_val is not None and fval < min_val:
        return False, f"'{param_name}' ({fval}) è inferiore al minimo consentito ({min_val})."
    return True, ""


def validate_string_choice(value: Any, param_name: str,
                            allowed_values: list[str]) -> tuple[bool, str]:
    if str(value).upper() not in [v.upper() for v in allowed_values]:
        return False, (f"'{param_name}' deve essere uno tra "
                       f"{allowed_values}, ricevuto: '{value}'.")
    return True, ""
