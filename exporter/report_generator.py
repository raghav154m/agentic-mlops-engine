import os
from xml.sax.saxutils import escape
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
            f"Selected model: <b>{metrics.get('estimator')}</b>, nested {metrics.get('cv_folds')}-fold cross-validation "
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

    # Section 3: Candidate comparison
    candidates = metrics.get("candidates") if metrics else None
    if candidates:
        primary = metrics.get("primary_metric")
        story.append(Paragraph("3. Candidate Models", section_style))
        story.append(Paragraph(
            f"Each candidate was cross-validated on all rows; the best on {primary} was kept. "
            "The scores in section 2 come from nested cross-validation, which also accounts for this choice.",
            body_style,
        ))
        rows = [["Model", primary, "Selected"]]
        for name, scores in candidates.items():
            rows.append([name, f"{scores.get(primary, float('nan')):.4f}", "yes" if name == metrics.get("estimator") else ""])
        ct = Table(rows, colWidths=[220, 120, 80])
        ct.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ]))
        story.append(Spacer(1, 4))
        story.append(ct)
        story.append(Spacer(1, 10))

    # Section 4: Strategy chosen by the LLM
    if strategy:
        story.append(Paragraph("4. Strategy", section_style))
        story.append(Paragraph(escape(strategy.get("rationale", "")), body_style))
        story.append(Spacer(1, 4))
        facts = [
            ("Dropped columns", ", ".join(strategy.get("columns_to_drop", [])) or "none"),
            ("Text converted to numbers", ", ".join(strategy.get("text_number_columns", [])) or "none"),
            ("Numeric columns", f"impute {strategy.get('numeric_imputation')}, scale {strategy.get('numeric_scaling')}"),
            ("Categorical columns", f"{strategy.get('categorical_encoding')} encoding"),
        ]
        for label, value in facts:
            story.append(Paragraph(f"• <b>{label}:</b> {escape(str(value))}", body_style))
        for step in strategy.get("feature_engineering", []):
            story.append(Paragraph(
                f"• <b>New feature {escape(step.get('name', ''))}:</b> {escape(step.get('description', ''))}", body_style))
        for c in strategy.get("candidate_models", []):
            story.append(Paragraph(
                f"• <b>Candidate {escape(c.get('algorithm', ''))}:</b> {escape(c.get('reason', ''))}", body_style))

    doc.build(story)
    return output_path