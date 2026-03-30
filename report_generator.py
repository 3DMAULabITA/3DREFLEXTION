# =============================================================================
# report_generator.py — Generazione automatica del report tecnico-scientifico
#
# Questo modulo implementa la Direzione #3:
# genera un documento Word strutturato al termine di una sessione di lavoro.
# Il formato e' compatibile con le schede di documentazione del rilievo
# architettonico (schema GeRMA) e con le relazioni tecniche di settore.
#
# Dipendenza: python-docx (pip install python-docx)
# =============================================================================

import os
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

logger = logging.getLogger(__name__)


# =============================================================================
# Struttura dati per la sessione
# =============================================================================

class SessionEntry:
    """Raccoglie tutti i dati di una singola esecuzione nella sessione."""

    def __init__(self, workflow_id, workflow_name, user_prompt,
                 parameters, command, execution_result, evaluation_result):
        self.workflow_id       = workflow_id
        self.workflow_name     = workflow_name
        self.user_prompt       = user_prompt
        self.parameters        = parameters
        self.command           = command
        self.execution_result  = execution_result
        self.evaluation_result = evaluation_result
        self.timestamp         = datetime.now()


# =============================================================================
# Utilità di formattazione
# =============================================================================

STATUS_COLORS = {
    "compliant":       RGBColor(0x27, 0xAE, 0x60),    # verde
    "warning":         RGBColor(0xE8, 0xA8, 0x38),    # arancione
    "non_compliant":   RGBColor(0xD9, 0x4A, 0x4A),    # rosso
    "not_applicable":  RGBColor(0x7F, 0x8C, 0x8D),    # grigio
}

STATUS_LABELS_IT = {
    "compliant":      "CONFORME",
    "warning":        "ATTENZIONE",
    "non_compliant":  "NON CONFORME",
    "not_applicable": "N/A",
}

CATEGORY_COLORS = {
    "Pre-processing":      RGBColor(0x4A, 0x90, 0xD9),
    "Analisi Geometrica":  RGBColor(0xE8, 0xA8, 0x38),
    "Analisi Temporale":   RGBColor(0xD9, 0x4A, 0x4A),
    "Interoperabilita BIM":RGBColor(0x5C, 0xB8, 0x5C),
    "Documentazione":      RGBColor(0x9B, 0x59, 0xB6),
    "Analisi Avanzata":    RGBColor(0x1A, 0xBC, 0x9C),
}


def set_cell_bg(cell, hex_color: str):
    """Imposta il colore di sfondo di una cella tabella."""
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_horizontal_rule(doc: Document, color: str = "2C3E50"):
    """Aggiunge una riga orizzontale colorata come separatore."""
    p  = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pb  = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"),  "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    pb.append(bottom)
    pPr.append(pb)
    p.paragraph_format.space_after = Pt(6)
    return p


def apply_heading_style(paragraph, level: int, color_rgb: Optional[RGBColor] = None):
    """Applica stile heading con colore opzionale."""
    style_map = {1: "Heading 1", 2: "Heading 2", 3: "Heading 3"}
    try:
        paragraph.style = style_map.get(level, "Heading 2")
    except KeyError:
        pass
    if color_rgb:
        for run in paragraph.runs:
            run.font.color.rgb = color_rgb


# =============================================================================
# Sezioni del documento
# =============================================================================

def write_cover_page(doc: Document, session_entries: list, output_dir: str):
    """Pagina di copertina con metadati della sessione."""

    # Titolo principale
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("REPORT DI ANALISI")
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = subtitle.add_run("Nuvola di Punti 3D — Rilievo Architettonico")
    run2.font.size = Pt(16)
    run2.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    doc.add_paragraph()

    add_horizontal_rule(doc, "2980B9")

    # Metadati sessione
    doc.add_paragraph()
    meta_table = doc.add_table(rows=5, cols=2)
    meta_table.style = "Table Grid"

    meta_data = [
        ("Data elaborazione",    datetime.now().strftime("%d/%m/%Y %H:%M")),
        ("Workflow eseguiti",    str(len(session_entries))),
        ("Sistema",              "CloudCompare NLP Interface — PoC ICAR/17"),
        ("Modello LLM",          "Ollama (locale — no cloud)"),
        ("Directory output",     output_dir),
    ]

    for i, (key, value) in enumerate(meta_data):
        row = meta_table.rows[i]
        set_cell_bg(row.cells[0], "EBF5FB")
        key_para = row.cells[0].paragraphs[0]
        key_run  = key_para.add_run(key)
        key_run.font.bold = True
        key_run.font.size = Pt(10)
        val_para = row.cells[1].paragraphs[0]
        val_para.add_run(value).font.size = Pt(10)

    doc.add_paragraph()
    add_horizontal_rule(doc)

    # Descrizione del sistema
    doc.add_paragraph()
    system_p = doc.add_paragraph()
    system_p.add_run("Il presente report è stato generato automaticamente da ")
    bold_run = system_p.add_run("CloudCompare NLP Interface")
    bold_run.font.bold = True
    system_p.add_run(
        ", un sistema proof-of-concept sviluppato nell'ambito del settore ICAR/17 "
        "che traduce richieste in linguaggio naturale in workflow di analisi 3D eseguiti "
        "tramite CloudCompare CLI. Il sistema utilizza un modello LLM locale (Ollama) "
        "per l'interpretazione degli intent e un'ontologia di dominio per la generazione "
        "dei comandi. I risultati sono stati valutati automaticamente rispetto alle "
        "normative di riferimento del settore (UNI 11182, GeRMA, USIBD LOA)."
    )
    system_p.runs[-1].font.size = Pt(10)
    system_p.runs[-1].font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    doc.add_page_break()


def write_workflow_summary_table(doc: Document, session_entries: list):
    """Tabella riepilogativa di tutti i workflow eseguiti nella sessione."""

    h = doc.add_heading("1. Riepilogo Elaborazioni", level=1)
    apply_heading_style(h, 1, RGBColor(0x2C, 0x3E, 0x50))

    doc.add_paragraph(
        "La seguente tabella riepiloga tutti i workflow eseguiti durante la sessione "
        "con il relativo stato di conformità normativa."
    ).runs[0].font.size = Pt(10)

    doc.add_paragraph()

    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    headers = ["#", "Workflow", "Stato", "Tempo (s)", "File prodotti"]
    header_row = table.rows[0]
    for i, h_text in enumerate(headers):
        cell = header_row.cells[i]
        set_cell_bg(cell, "2C3E50")
        p = cell.paragraphs[0]
        run = p.add_run(h_text)
        run.font.bold  = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        run.font.size  = Pt(9)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for idx, entry in enumerate(session_entries, 1):
        row = table.add_row()

        # #
        row.cells[0].paragraphs[0].add_run(str(idx)).font.size = Pt(9)
        row.cells[0].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Workflow
        wf_run = row.cells[1].paragraphs[0].add_run(
            f"{entry.workflow_id}\n{entry.workflow_name}"
        )
        wf_run.font.size = Pt(9)
        wf_run.font.bold = True

        # Stato
        ev = entry.evaluation_result
        if ev:
            status  = ev.compliance_status
            label   = STATUS_LABELS_IT.get(status, "N/A")
            color   = STATUS_COLORS.get(status, RGBColor(0x7F, 0x8C, 0x8D))
            s_run   = row.cells[2].paragraphs[0].add_run(label)
            s_run.font.bold       = True
            s_run.font.color.rgb  = color
            s_run.font.size       = Pt(9)
            row.cells[2].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            row.cells[2].paragraphs[0].add_run("—").font.size = Pt(9)

        # Tempo
        if entry.execution_result:
            row.cells[3].paragraphs[0].add_run(
                str(entry.execution_result.execution_time_seconds)
            ).font.size = Pt(9)
            row.cells[3].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

        # File
        if entry.execution_result and entry.execution_result.output_files:
            files_text = "\n".join(
                Path(f).name for f in entry.execution_result.output_files[:3]
            )
            if len(entry.execution_result.output_files) > 3:
                files_text += f"\n(+{len(entry.execution_result.output_files)-3} altri)"
            row.cells[4].paragraphs[0].add_run(files_text).font.size = Pt(8)

        # Righe alternate
        if idx % 2 == 0:
            for cell in row.cells:
                set_cell_bg(cell, "F4F6F7")

    doc.add_paragraph()


def write_workflow_detail(doc: Document, entry: SessionEntry, index: int):
    """Sezione dettagliata per ogni workflow eseguito."""

    ev = entry.evaluation_result
    status_color = STATUS_COLORS.get(
        ev.compliance_status if ev else "not_applicable",
        RGBColor(0x7F, 0x8C, 0x8D)
    )

    # Titolo sezione
    heading_text = f"{index + 1}. {entry.workflow_id} — {entry.workflow_name}"
    h = doc.add_heading(heading_text, level=2)
    apply_heading_style(h, 2, status_color)

    # Timestamp
    ts_p = doc.add_paragraph()
    ts_p.add_run(f"Eseguito il: {entry.timestamp.strftime('%d/%m/%Y %H:%M:%S')}  |  "
                 f"Durata: {entry.execution_result.execution_time_seconds if entry.execution_result else 'N/A'}s")
    ts_p.runs[0].font.size = Pt(9)
    ts_p.runs[0].font.color.rgb = RGBColor(0x77, 0x77, 0x77)

    doc.add_paragraph()

    # 2.1 Prompt originale
    h3 = doc.add_heading("Richiesta originale (prompt utente)", level=3)
    apply_heading_style(h3, 3)
    prompt_p = doc.add_paragraph()
    prompt_p.style = "Quote" if "Quote" in [s.name for s in doc.styles] else "Normal"
    prompt_run = prompt_p.add_run(f'"{entry.user_prompt}"')
    prompt_run.font.italic = True
    prompt_run.font.size   = Pt(10)
    prompt_run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

    doc.add_paragraph()

    # 2.2 Parametri
    h3 = doc.add_heading("Parametri di elaborazione", level=3)
    apply_heading_style(h3, 3)

    if entry.parameters:
        param_table = doc.add_table(rows=1, cols=2)
        param_table.style = "Table Grid"
        for cell in param_table.rows[0].cells:
            set_cell_bg(cell, "2C3E50")
        param_table.rows[0].cells[0].paragraphs[0].add_run("Parametro").font.color.rgb = RGBColor(255, 255, 255)
        param_table.rows[0].cells[1].paragraphs[0].add_run("Valore").font.color.rgb    = RGBColor(255, 255, 255)
        for k, v in entry.parameters.items():
            row = param_table.add_row()
            row.cells[0].paragraphs[0].add_run(k).font.size = Pt(9)
            row.cells[1].paragraphs[0].add_run(str(v)).font.size = Pt(9)

    doc.add_paragraph()

    # 2.3 Comando CLI generato
    h3 = doc.add_heading("Comando CloudCompare generato", level=3)
    apply_heading_style(h3, 3)
    cmd_p = doc.add_paragraph()
    cmd_run = cmd_p.add_run(entry.command if entry.command else "N/A")
    cmd_run.font.name = "Courier New"
    cmd_run.font.size = Pt(8)
    cmd_run.font.color.rgb = RGBColor(0x1A, 0x5F, 0x1A)

    doc.add_paragraph()

    # 2.4 Valutazione scientifica
    if ev:
        h3 = doc.add_heading("Valutazione scientifica", level=3)
        apply_heading_style(h3, 3)

        # Badge stato conformità
        status_p = doc.add_paragraph()
        label_text = STATUS_LABELS_IT.get(ev.compliance_status, "N/A")
        badge_run  = status_p.add_run(f"  {label_text}  ")
        badge_run.font.bold       = True
        badge_run.font.color.rgb  = status_color
        badge_run.font.size       = Pt(11)
        status_p.add_run(f"  {ev.compliance_label}").font.size = Pt(10)

        doc.add_paragraph()

        # Metriche
        if ev.metrics_extracted:
            h3 = doc.add_heading("Metriche estratte", level=3)
            apply_heading_style(h3, 3)
            m_table = doc.add_table(rows=1, cols=2)
            m_table.style = "Table Grid"
            set_cell_bg(m_table.rows[0].cells[0], "EBF5FB")
            set_cell_bg(m_table.rows[0].cells[1], "EBF5FB")
            m_table.rows[0].cells[0].paragraphs[0].add_run("Metrica").font.bold = True
            m_table.rows[0].cells[1].paragraphs[0].add_run("Valore").font.bold  = True
            for metric, value in ev.metrics_extracted.items():
                row = m_table.add_row()
                row.cells[0].paragraphs[0].add_run(metric.replace("_", " ").title()).font.size = Pt(9)
                row.cells[1].paragraphs[0].add_run(str(value)).font.size = Pt(9)
            doc.add_paragraph()

        # Interpretazione
        interp_p = doc.add_paragraph()
        interp_p.add_run("Interpretazione: ").font.bold = True
        interp_p.add_run(ev.interpretation).font.size   = Pt(10)

        # Raccomandazioni
        if ev.recommendations:
            doc.add_paragraph()
            h3 = doc.add_heading("Raccomandazioni", level=3)
            apply_heading_style(h3, 3)
            for rec in ev.recommendations:
                rec_p = doc.add_paragraph(style="List Bullet")
                rec_p.add_run(rec).font.size = Pt(10)

        # Riferimenti normativi
        if ev.normative_references:
            doc.add_paragraph()
            norm_p = doc.add_paragraph()
            norm_p.add_run("Norme di riferimento: ").font.bold = True
            norm_p.add_run(", ".join(ev.normative_references)).font.size = Pt(9)

    # File prodotti
    if entry.execution_result and entry.execution_result.output_files:
        doc.add_paragraph()
        h3 = doc.add_heading("File prodotti", level=3)
        apply_heading_style(h3, 3)
        for f_path in entry.execution_result.output_files:
            fp = doc.add_paragraph(style="List Bullet")
            fp.add_run(f_path).font.size = Pt(9)
            fp.runs[0].font.name = "Courier New"

    add_horizontal_rule(doc)
    doc.add_paragraph()


def write_conclusions(doc: Document, session_entries: list):
    """Sezione conclusiva con sintesi e riferimenti metodologici."""

    h = doc.add_heading("Conclusioni e Note Metodologiche", level=1)
    apply_heading_style(h, 1, RGBColor(0x2C, 0x3E, 0x50))

    # Statistiche sessione
    total     = len(session_entries)
    compliant = sum(1 for e in session_entries
                    if e.evaluation_result and
                    e.evaluation_result.compliance_status == "compliant")
    warnings  = sum(1 for e in session_entries
                    if e.evaluation_result and
                    e.evaluation_result.compliance_status == "warning")
    non_comp  = sum(1 for e in session_entries
                    if e.evaluation_result and
                    e.evaluation_result.compliance_status == "non_compliant")

    stats_table = doc.add_table(rows=1, cols=4)
    stats_table.style = "Table Grid"
    stats_data = [
        ("Workflow totali", str(total),    "2C3E50", "FFFFFF"),
        ("Conformi",        str(compliant),"27AE60", "FFFFFF"),
        ("Attenzione",      str(warnings), "E8A838", "FFFFFF"),
        ("Non conformi",    str(non_comp), "D94A4A", "FFFFFF"),
    ]
    for i, (label, value, bg, fg) in enumerate(stats_data):
        cell = stats_table.rows[0].cells[i]
        set_cell_bg(cell, bg)
        p   = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(f"{value}\n").font.color.rgb = RGBColor(
            int(fg[0:2], 16), int(fg[2:4], 16), int(fg[4:6], 16)
        )
        p.runs[0].font.size = Pt(18)
        p.runs[0].font.bold = True
        label_run = p.add_run(label)
        label_run.font.color.rgb = RGBColor(
            int(fg[0:2], 16), int(fg[2:4], 16), int(fg[4:6], 16)
        )
        label_run.font.size = Pt(9)

    doc.add_paragraph()

    # Note metodologiche
    h2 = doc.add_heading("Note metodologiche", level=2)
    apply_heading_style(h2, 2)

    notes = [
        "Il sistema CloudCompare NLP Interface utilizza un modello LLM locale (Ollama) "
        "per la classificazione degli intent e l'estrazione dei parametri. "
        "Nessun dato è stato trasmesso a servizi cloud esterni.",

        "I comandi CloudCompare sono stati generati deterministicamente dal "
        "Workflow Registry (ontologia YAML di dominio ICAR/17) e validati "
        "tramite Pydantic prima dell'esecuzione. La catena di generazione è "
        "completamente tracciabile e riproducibile.",

        "La valutazione normativa è stata prodotta automaticamente dall'LLM "
        "sulla base delle soglie codificate in norms.yaml. "
        "Si raccomanda la verifica da parte di un tecnico qualificato "
        "prima dell'utilizzo in contesti professionali.",

        "I file di log completi di ogni esecuzione sono disponibili nella "
        "sottocartella /logs della directory di output."
    ]

    for note in notes:
        p = doc.add_paragraph(style="List Number")
        p.add_run(note).font.size = Pt(10)

    doc.add_paragraph()

    # Riferimenti
    h2 = doc.add_heading("Riferimenti normativi citati", level=2)
    apply_heading_style(h2, 2)

    all_refs = set()
    for entry in session_entries:
        if entry.evaluation_result:
            all_refs.update(entry.evaluation_result.normative_references)

    ref_list = sorted(all_refs) if all_refs else ["Nessun riferimento normativo citato."]
    for ref in ref_list:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(ref).font.size = Pt(10)


# =============================================================================
# Funzione principale
# =============================================================================

def generate_report(session_entries: list,
                     output_path:     str,
                     output_dir:      str = "") -> str:
    """
    Genera il report Word completo della sessione di lavoro.

    Args:
        session_entries: lista di SessionEntry con tutti i dati della sessione
        output_path:     percorso completo del file .docx da generare
        output_dir:      cartella di output (per metadati copertina)

    Returns:
        Percorso del file generato
    """
    if not session_entries:
        raise ValueError("Nessuna elaborazione da includere nel report.")

    logger.info(f"Generazione report per {len(session_entries)} workflow...")

    doc = Document()

    # Impostazioni pagina A4
    for section in doc.sections:
        section.page_width   = Cm(21.0)
        section.page_height  = Cm(29.7)
        section.left_margin  = Cm(2.5)
        section.right_margin = Cm(2.5)
        section.top_margin   = Cm(2.5)
        section.bottom_margin= Cm(2.0)

    # Costruzione documento
    write_cover_page(doc, session_entries, output_dir)
    write_workflow_summary_table(doc, session_entries)
    doc.add_paragraph()

    h = doc.add_heading("2. Dettaglio delle Elaborazioni", level=1)
    apply_heading_style(h, 1, RGBColor(0x2C, 0x3E, 0x50))
    doc.add_paragraph()

    for i, entry in enumerate(session_entries):
        write_workflow_detail(doc, entry, i)

    write_conclusions(doc, session_entries)

    # Salvataggio
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)
    logger.info(f"Report salvato: {output_path}")
    return output_path
