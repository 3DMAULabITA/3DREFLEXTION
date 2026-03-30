# =============================================================================
# executor.py — Esecuzione CLI e raccolta output
# =============================================================================

import subprocess
import logging
import time
from pathlib import Path
from datetime import datetime

# Import diretto — tutti i file sono nella stessa cartella
from schemas import ExecutionResult

logger = logging.getLogger(__name__)


def get_files_snapshot(output_dir: str) -> set[str]:
    """Snapshot dei file presenti nella cartella output."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return {str(f) for f in path.rglob("*") if f.is_file()}


def get_new_files(output_dir: str, snapshot_before: set[str]) -> list[str]:
    """Restituisce i file creati dopo lo snapshot."""
    snapshot_after = {str(f) for f in Path(output_dir).rglob("*") if f.is_file()}
    return sorted(snapshot_after - snapshot_before)


def parse_cc_log(stdout: str) -> dict:
    """Estrae metriche dal log di CloudCompare."""
    metrics = {}
    for line in stdout.splitlines():
        ll = line.lower()
        if "mean dist" in ll:
            metrics["mean_distance"] = line.strip()
        if "std. dev" in ll or "std dev" in ll:
            metrics["std_deviation"] = line.strip()
        if "max dist" in ll:
            metrics["max_distance"] = line.strip()
        if "final rms" in ll:
            metrics["icp_rms"] = line.strip()
    return metrics


def execute_command(command: str,
                    workflow_id: str,
                    output_dir: str,
                    timeout: int = 300) -> ExecutionResult:
    """
    Esegue il comando CloudCompare tramite subprocess.
    Su Windows la finestra splash/GUI di CloudCompare viene soppressa
    tramite STARTUPINFO (SW_HIDE) e CREATE_NO_WINDOW.

    Args:
        command:     Stringa CLI completa
        workflow_id: ID workflow per il logging
        output_dir:  Directory di output
        timeout:     Timeout in secondi (default 5 minuti)

    Returns:
        ExecutionResult con tutti i dettagli dell'esecuzione
    """
    logger.info(f"Avvio {workflow_id} — comando:\n{command}")
    snapshot = get_files_snapshot(output_dir)
    start    = time.time()

    # ------------------------------------------------------------------
    # Configurazione subprocess: sopprime TUTTE le finestre di CloudCompare
    #
    # Strategia a tre livelli:
    #   1. -SILENT nel comando CLI  → CloudCompare non apre GUI/splash
    #   2. STARTUPINFO SW_HIDE      → nasconde la console cmd.exe figlia
    #   3. CREATE_NO_WINDOW         → previene qualsiasi finestra console
    #   4. DETACHED_PROCESS         → stacca il processo dalla sessione utente
    #   5. shell=False + shlex      → evita la finestra cmd.exe intermedia
    #      che shell=True crea su Windows prima di lanciare CloudCompare
    # ------------------------------------------------------------------
    import sys as _sys
    import shlex as _shlex

    # Parsing comando: su Windows manteniamo la stringa (shlex non gestisce
    # correttamente i path con backslash); su Linux/Mac usiamo shlex.split
    if _sys.platform == "win32":
        cmd_arg = command          # stringa — subprocess usa CreateProcess
    else:
        cmd_arg = _shlex.split(command)

    kwargs: dict = dict(
        args           = cmd_arg,
        shell          = False,    # NO shell intermedia — nasconde cmd.exe
        capture_output = True,
        text           = True,
        timeout        = timeout,
    )

    if _sys.platform == "win32":
        import subprocess as _sp
        si             = _sp.STARTUPINFO()
        si.dwFlags    |= _sp.STARTF_USESHOWWINDOW
        si.wShowWindow = 0         # SW_HIDE
        kwargs["startupinfo"]   = si
        kwargs["creationflags"] = (
            _sp.CREATE_NO_WINDOW |
            _sp.DETACHED_PROCESS
        )

    try:
        result = subprocess.run(**kwargs)

        elapsed   = round(time.time() - start, 3)
        new_files = get_new_files(output_dir, snapshot)
        metrics   = parse_cc_log(result.stdout)

        logger.info(f"Completato in {elapsed}s — returncode: {result.returncode}")
        if metrics:
            logger.info(f"Metriche: {metrics}")
        logger.info(f"Nuovi file: {new_files}")

        success   = result.returncode == 0
        error_msg = None
        if not success:
            error_msg = (f"CloudCompare ha restituito codice {result.returncode}. "
                         f"Stderr: {result.stderr[:500]}")
            logger.error(error_msg)

        return ExecutionResult(
            success                = success,
            workflow_id            = workflow_id,
            command_executed       = command,
            output_files           = new_files,
            stdout                 = result.stdout,
            stderr                 = result.stderr,
            execution_time_seconds = elapsed,
            error_message          = error_msg
        )

    except subprocess.TimeoutExpired:
        elapsed = round(time.time() - start, 3)
        msg = f"Timeout: CloudCompare non ha completato entro {timeout}s."
        logger.error(msg)
        return ExecutionResult(
            success=False, workflow_id=workflow_id,
            command_executed=command, output_files=[],
            stdout="", stderr="",
            execution_time_seconds=elapsed, error_message=msg
        )

    except FileNotFoundError:
        msg = "CloudCompare non trovato. Verifica il path in config.yaml."
        logger.error(msg)
        return ExecutionResult(
            success=False, workflow_id=workflow_id,
            command_executed=command, output_files=[],
            stdout="", stderr="",
            execution_time_seconds=0.0, error_message=msg
        )

    except Exception as e:
        msg = f"Errore imprevisto: {str(e)}"
        logger.error(msg, exc_info=True)
        return ExecutionResult(
            success=False, workflow_id=workflow_id,
            command_executed=command, output_files=[],
            stdout="", stderr="",
            execution_time_seconds=0.0, error_message=msg
        )


# Workflows che usano EXTRACT_CC: in caso MERGE_CLOUDS non riduca a 1 file,
# teniamo solo il file più grande (più punti = risultato più completo)
_EXTRACT_CC_WORKFLOWS = {"WF-04", "WF-12", "WF-16", "WF-17"}


def keep_largest_file(output_files: list[str],
                       workflow_id: str) -> list[str]:
    """
    Se il workflow usa EXTRACT_CC e sono stati prodotti più file,
    elimina tutti tranne il più grande (in bytes, proxy del numero di punti).

    Questo è un fallback di sicurezza: il template aggiorna MERGE_CLOUDS
    dovrebbe già ridurre l'output a un solo file. Questa funzione gestisce
    eventuali edge-case dove MERGE_CLOUDS non sia disponibile o fallisca.

    Returns:
        Lista con al massimo 1 file (il più grande).
    """
    if workflow_id not in _EXTRACT_CC_WORKFLOWS:
        return output_files

    # Filtra solo i file punto-nuvola (esclude log, ecc.)
    cloud_exts = {'.las', '.laz', '.bin', '.ply', '.pcd', '.e57'}
    cloud_files = [f for f in output_files
                   if Path(f).suffix.lower() in cloud_exts and Path(f).exists()]

    if len(cloud_files) <= 1:
        return output_files   # già 1 solo file, niente da fare

    # Ordina per dimensione decrescente
    cloud_files.sort(key=lambda f: Path(f).stat().st_size, reverse=True)
    largest  = cloud_files[0]
    to_delete = cloud_files[1:]

    deleted = []
    for fpath in to_delete:
        try:
            Path(fpath).unlink()
            deleted.append(Path(fpath).name)
            logger.info(f"keep_largest: eliminato file intermedio '{fpath}'")
        except Exception as e:
            logger.warning(f"keep_largest: impossibile eliminare '{fpath}': {e}")

    if deleted:
        logger.info(
            f"keep_largest ({workflow_id}): mantenuto '{Path(largest).name}', "
            f"eliminati: {deleted}"
        )

    # Ricostruisce la lista: file non-cloud invariati + solo il largest
    non_cloud = [f for f in output_files if f not in cloud_files]
    return non_cloud + [largest]
_WF_SEMANTIC_TAG = {
    "WF-01": "c2c_comparison",
    "WF-02": "section",
    "WF-03": "density_check",
    "WF-04": "vertical_planes",
    "WF-05": "subsampled",
    "WF-06": "sor_filtered",
    "WF-07": "icp_merged",
    "WF-08": "roughness",
    "WF-09": "curvature",
    "WF-10": "features_multiscale",
    "WF-11": "c2m_bim",
    "WF-12": "horizontal_planes",
    "WF-13": "raster_2d5",
    "WF-14": "geometric_moments",
    "WF-15": "normals_hsv",
    "WF-16": "columns",
    "WF-17": "vaults_domes_ransac",
}


def rename_output_files(output_files: list[str],
                         workflow_id: str,
                         semantic_tag: str = "") -> list[str]:
    """
    Rinomina i file prodotti da CloudCompare con un nome semanticamente
    significativo nel formato: {WF-ID}_{semantic_tag}_{YYYYMMDD_HHMMSS}_{v}.ext
    
    Args:
        output_files:  Lista di percorsi assoluti dei file da rinominare
        workflow_id:   ID workflow (es. "WF-04")
        semantic_tag:  Keyword aggiuntiva estratta dall'intent (opzionale)
    
    Returns:
        Lista di nuovi percorsi (stesso ordine di output_files)
    """
    if not output_files:
        return []

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_tag = _WF_SEMANTIC_TAG.get(workflow_id, workflow_id.lower().replace("-", ""))

    # Combina il tag del workflow con quello semantico estratto dal prompt
    full_tag = base_tag
    if semantic_tag:
        # Normalizza: minuscolo, spazi → underscore, max 30 caratteri
        clean = semantic_tag.lower().replace(" ", "_")[:30]
        full_tag = f"{base_tag}_{clean}"

    renamed = []
    for i, fpath in enumerate(output_files):
        p = Path(fpath)
        if not p.exists():
            renamed.append(fpath)
            continue

        version  = f"v{i+1}" if len(output_files) > 1 else "v1"
        new_name = f"{workflow_id}_{full_tag}_{ts}_{version}{p.suffix}"
        new_path = p.parent / new_name

        try:
            p.rename(new_path)
            renamed.append(str(new_path))
            logger.info(f"Rinominato: {p.name} → {new_name}")
        except Exception as e:
            logger.warning(f"Rinomina fallita per {p.name}: {e}")
            renamed.append(fpath)   # fallback: percorso originale

    return renamed


def save_execution_log(result: ExecutionResult, log_dir: str) -> str:
    """Salva un log testuale dell'esecuzione per la riproducibilità."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path(log_dir) / f"exec_{result.workflow_id}_{ts}.log"

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Timestamp:      {ts}\n")
        f.write(f"Workflow:       {result.workflow_id}\n")
        f.write(f"Success:        {result.success}\n")
        f.write(f"Elapsed:        {result.execution_time_seconds}s\n\n")
        f.write(f"=== COMMAND ===\n{result.command_executed}\n\n")
        f.write(f"=== OUTPUT FILES ===\n")
        for fp in result.output_files:
            f.write(f"  {fp}\n")
        f.write(f"\n=== STDOUT ===\n{result.stdout}\n")
        if result.stderr:
            f.write(f"\n=== STDERR ===\n{result.stderr}\n")
        if result.error_message:
            f.write(f"\n=== ERROR ===\n{result.error_message}\n")

    logger.info(f"Log salvato: {log_path}")
    return str(log_path)
