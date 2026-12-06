import os
import json
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def generate_pdf_report(
    output_path: str,
    dataset_path: str,
    target_column: str,
    profile: dict,
    strategy: dict,
    metrics: dict,
    execution_status: bool,
    retries_used: int
) -> str:
    """Generates an executive PDF summary report of the autonomous MLOps run."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(output_path, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=12
    )
    
    section_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=10,
        spaceAfter=6
    )
    
    body_style = styles['BodyText']
    
    story = []
    
    # Title
    story.append(Paragraph("Autonomous Agentic MLOps — Run Summary", title_style))
    story.append(Spacer(1, 8))
    
    # Metadata Table
    # Plain text: ReportLab's built-in fonts cannot draw emoji.
    status_text = "Success" if execution_status else "Failed"
    summary_data = [
        ["Dataset Target", f"{dataset_path} (Target: {target_column})"],
        ["Pipeline Status", status_text],
        ["Debugger Retries", str(retries_used)]
    ]
    t = Table(summary_data, colWidths=[140, 380])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 14))
    
    # Section 1: Profiling
    story.append(Paragraph("1. Dataset Profiling Summary", section_style))
    shape = profile.get("dataset_shape", {})
    col_count = len(profile.get("columns", {}))
    story.append(Paragraph(f"• <b>Dimensions:</b> {shape.get('rows', 'N/A')} rows, {shape.get('columns', col_count)} columns", body_style))
    target_info = profile.get("target", {})
    if target_info:
        story.append(Paragraph(f"• <b>Problem type:</b> {target_info.get('problem_type')}", body_style))
        if target_info.get("class_distribution"):
            dist = ", ".join(f"{k}: {v}" for k, v in target_info["class_distribution"].items())
            story.append(Paragraph(f"• <b>Class distribution:</b> {dist}", body_style))
    story.append(Spacer(1, 10))

    # Section 2: Model performance, computed by the fixed evaluation harness
    if metrics:
        story.append(Paragraph("2. Model Performance (cross-validated)", section_style))
        story.append(Paragraph(
            f"Estimator: <b>{metrics.get('estimator')}</b>, {metrics.get('cv_folds')}-fold cross-validation "
            f"on {metrics.get('rows')} rows. Primary metric: <b>{metrics.get('primary_metric')}</b>.",
            body_style,
        ))
        rows = [["Metric", "Model", "Baseline"]]
        for name, value in metrics.get("model", {}).items():
            rows.append([name, f"{value:.4f}", f"{metrics.get('baseline', {}).get(name, float('nan')):.4f}"])
        mt = Table(rows, colWidths=[180, 120, 120])
        mt.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ]))
        story.append(Spacer(1, 4))
        story.append(mt)
        verdict = ("The model beats the baseline." if metrics.get("beats_baseline")
                   else "Warning: the model does NOT beat the baseline.")
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>{verdict}</b>", body_style))
        story.append(Spacer(1, 10))

    # Section 3: Strategy
    story.append(Paragraph("3. LLM Transformation Strategy", section_style))
    strat = strategy.get("data_strategy", {})
    
    for category, header in [("data_cleaning", "Data Cleaning"), ("feature_engineering", "Feature Engineering"), ("model_selection", "Model Selection")]:
        steps = strat.get(category, {}).get("steps", [])
        if steps:
            story.append(Paragraph(f"<b>{header}:</b>", body_style))
            for s in steps:
                step_name = s.get("step", "")
                desc = s.get("description", "")
                cols = ", ".join(s.get("column_names", []))
                story.append(Paragraph(f"• <i>{step_name}</i> ({cols}): {desc}", body_style))
            story.append(Spacer(1, 6))
    model_selection = strat.get("model_selection", {})
    if model_selection.get("algorithm"):
        story.append(Paragraph(f"<b>Model selection:</b> {model_selection['algorithm']}", body_style))

    doc.build(story)
    return output_path