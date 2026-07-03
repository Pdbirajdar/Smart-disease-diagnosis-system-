"""
Enhanced PDF Report Generator for Disease Diagnosis System
Includes: Confidence Score, Risk Level, BMI, Recommendations, Doctor Review
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime
import os, json


class DiagnosisReportGenerator:
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()

    def _create_custom_styles(self):
        self.title_style = ParagraphStyle(
            'CustomTitle', parent=self.styles['Heading1'],
            fontSize=22, textColor=colors.HexColor('#1e40af'),
            spaceAfter=6, alignment=TA_CENTER, fontName='Helvetica-Bold'
        )
        self.subtitle_style = ParagraphStyle(
            'Subtitle', parent=self.styles['Normal'],
            fontSize=10, textColor=colors.HexColor('#64748b'),
            spaceAfter=20, alignment=TA_CENTER
        )
        self.heading_style = ParagraphStyle(
            'CustomHeading', parent=self.styles['Heading2'],
            fontSize=13, textColor=colors.HexColor('#1e40af'),
            spaceAfter=8, spaceBefore=14, fontName='Helvetica-Bold'
        )
        self.body_style = ParagraphStyle(
            'CustomBody', parent=self.styles['Normal'],
            fontSize=10, leading=15, textColor=colors.HexColor('#374151')
        )
        self.small_style = ParagraphStyle(
            'SmallBody', parent=self.styles['Normal'],
            fontSize=9, leading=13, textColor=colors.HexColor('#64748b')
        )
        self.bullet_style = ParagraphStyle(
            'Bullet', parent=self.styles['Normal'],
            fontSize=10, leading=15, textColor=colors.HexColor('#374151'),
            leftIndent=12, bulletIndent=0
        )

    def _risk_color(self, risk_level):
        mapping = {
            'High Risk':     colors.HexColor('#dc2626'),
            'Moderate Risk': colors.HexColor('#d97706'),
            'Low Risk':      colors.HexColor('#059669'),
        }
        return mapping.get(risk_level, colors.HexColor('#64748b'))

    def generate_diagnosis_report(self, patient_data, diagnosis_data, output_path):
        doc = SimpleDocTemplate(
            output_path, pagesize=letter,
            rightMargin=60, leftMargin=60,
            topMargin=60, bottomMargin=40
        )
        story = []

        # ── Header ──
        story.append(Paragraph("🏥 MEDICAL DIAGNOSIS REPORT", self.title_style))
        story.append(Paragraph("Smart AI-Powered Disease Diagnosis System", self.subtitle_style))
        story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#1e40af')))
        story.append(Spacer(1, 0.15*inch))

        # Report meta
        report_id = diagnosis_data.get('report_id', 'N/A')
        date      = diagnosis_data.get('test_date', datetime.now().strftime('%B %d, %Y'))
        status    = diagnosis_data.get('status', 'Pending Review')
        meta_data = [
            ['Report ID:', report_id, 'Generated:', date],
            ['Status:', status, 'Disease:', diagnosis_data.get('disease_type', 'N/A')],
        ]
        meta_table = Table(meta_data, colWidths=[1.2*inch, 2.5*inch, 1.2*inch, 2.5*inch])
        meta_table.setStyle(TableStyle([
            ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 9),
            ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#374151')),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 0.15*inch))

        # ── Patient Info ──
        story.append(Paragraph("PATIENT INFORMATION", self.heading_style))
        p = patient_data
        pt_data = [
            ['Name:', p.get('name','N/A'), 'Patient ID:', p.get('patient_id','N/A')],
            ['Age:', str(p.get('age','N/A')), 'Gender:', p.get('gender','N/A')],
        ]
        pt_table = Table(pt_data, colWidths=[1.2*inch, 2.5*inch, 1.2*inch, 2.5*inch])
        pt_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#f1f5f9')),
            ('BACKGROUND', (2,0), (2,-1), colors.HexColor('#f1f5f9')),
            ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 10),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
            ('BOTTOMPADDING', (0,0), (-1,-1), 8),
            ('TOPPADDING', (0,0), (-1,-1), 8),
        ]))
        story.append(pt_table)
        story.append(Spacer(1, 0.15*inch))

        # ── Diagnosis Results ──
        story.append(Paragraph("DIAGNOSIS RESULTS", self.heading_style))

        pred       = diagnosis_data.get('prediction', 'Unknown')
        confidence = diagnosis_data.get('confidence', 0)
        risk_level = diagnosis_data.get('risk_level', 'Low Risk')
        prob       = diagnosis_data.get('probability', 0)

        result_color = colors.HexColor('#dc2626') if pred.lower() in ('positive','malignant') else colors.HexColor('#059669')
        risk_color   = self._risk_color(risk_level)

        pos_pct = round(prob * 100, 1)
        neg_pct = round((1 - prob) * 100, 1)

        result_data = [
            ['ML Prediction:', Paragraph(f'<font color="#{result_color.hexval()[2:]}"><b>{pred}</b></font>', self.body_style),
             'Risk Level:', Paragraph(f'<font color="#{risk_color.hexval()[2:]}"><b>{risk_level}</b></font>', self.body_style)],
            ['Confidence Score:', f'{confidence:.1f}%',
             'Model Accuracy:', f"{diagnosis_data.get('model_accuracy', 'N/A')}%"],
            ['Positive Probability:', f'{pos_pct}%',
             'Negative Probability:', f'{neg_pct}%'],
        ]
        res_table = Table(result_data, colWidths=[1.5*inch, 2.2*inch, 1.5*inch, 2.2*inch])
        res_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#eff6ff')),
            ('BACKGROUND', (2,0), (2,-1), colors.HexColor('#eff6ff')),
            ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 10),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dbeafe')),
            ('BOTTOMPADDING', (0,0), (-1,-1), 8),
            ('TOPPADDING', (0,0), (-1,-1), 8),
        ]))
        story.append(res_table)
        story.append(Spacer(1, 0.1*inch))

        # BMI
        bmi = diagnosis_data.get('bmi')
        if bmi:
            bmi_data = [['BMI Value:', f'{bmi:.1f} kg/m²']]
            bmi_table = Table(bmi_data, colWidths=[1.5*inch, 5.9*inch])
            bmi_table.setStyle(TableStyle([
                ('FONTNAME', (0,0), (0,0), 'Helvetica-Bold'),
                ('FONTSIZE', (0,0), (-1,-1), 10),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
                ('TOPPADDING', (0,0), (-1,-1), 6),
            ]))
            story.append(bmi_table)

        story.append(Spacer(1, 0.15*inch))

        # ── Test Parameters ──
        if diagnosis_data.get('parameters'):
            story.append(Paragraph("TEST PARAMETERS", self.heading_style))
            parameters = diagnosis_data.get('parameters', {})
            if isinstance(parameters, str):
                try: parameters = json.loads(parameters)
                except: parameters = {}
            param_data = [['Parameter', 'Value']]
            for k, v in parameters.items():
                param_data.append([k, str(v) if not isinstance(v, dict) else str(v.get('value', v))])
            n = len(param_data)
            param_table = Table(param_data, colWidths=[3*inch, 4.4*inch])
            row_bgs = [colors.white, colors.HexColor('#f8fafc')] * (n // 2 + 1)
            style = TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1e40af')),
                ('TEXTCOLOR', (0,0), (-1,0), colors.white),
                ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                ('FONTSIZE', (0,0), (-1,-1), 9),
                ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
                ('BOTTOMPADDING', (0,0), (-1,-1), 6),
                ('TOPPADDING', (0,0), (-1,-1), 6),
            ])
            for i, bg in enumerate(row_bgs[1:n], 1):
                style.add('BACKGROUND', (0,i), (-1,i), bg)
            param_table.setStyle(style)
            story.append(param_table)
            story.append(Spacer(1, 0.15*inch))

        # ── ML Insights ──
        if diagnosis_data.get('ml_insights'):
            story.append(Paragraph("AI ANALYSIS INSIGHTS", self.heading_style))
            story.append(Paragraph(diagnosis_data['ml_insights'], self.body_style))
            story.append(Spacer(1, 0.15*inch))

        # ── Recommendations ──
        recs = diagnosis_data.get('recommendations')
        if recs and isinstance(recs, dict):
            story.append(Paragraph("HEALTH RECOMMENDATIONS", self.heading_style))

            rec_sections = [
                ('Recommended Diet', recs.get('diet', []), '#10b981'),
                ('Foods to Avoid',   recs.get('avoid', []), '#dc2626'),
                ('Exercise Plan',    recs.get('exercise', []), '#3b82f6'),
                ('Lifestyle Tips',   recs.get('lifestyle', []), '#8b5cf6'),
            ]
            for title, items, color_hex in rec_sections:
                if items:
                    story.append(Paragraph(f'<b><font color="{color_hex}">{title}:</font></b>', self.body_style))
                    for item in items:
                        story.append(Paragraph(f'• {item}', self.bullet_style))
                    story.append(Spacer(1, 0.05*inch))

            single_recs = [
                ('Water Intake', recs.get('water', ''), '#06b6d4'),
                ('Sleep', recs.get('sleep', ''), '#6366f1'),
                ('Doctor Consultation', recs.get('doctor', ''), '#f59e0b'),
            ]
            for title, value, color_hex in single_recs:
                if value:
                    story.append(Paragraph(
                        f'<b><font color="{color_hex}">{title}:</font></b> {value}',
                        self.body_style
                    ))
                    story.append(Spacer(1, 0.04*inch))
            story.append(Spacer(1, 0.1*inch))

        # ── Doctor Review ──
        doctor_review = diagnosis_data.get('doctor_review')
        if doctor_review:
            story.append(Paragraph("DOCTOR'S MEDICAL REVIEW", self.heading_style))
            dr_data = [
                ['Reviewed by:', doctor_review.get('doctor_name','N/A'),
                 'Specialization:', doctor_review.get('specialization','N/A')],
                ['Review Date:', doctor_review.get('review_date','N/A'),
                 'Status:', doctor_review.get('status','N/A')],
            ]
            dr_table = Table(dr_data, colWidths=[1.2*inch, 2.5*inch, 1.2*inch, 2.5*inch])
            dr_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0),(0,-1), colors.HexColor('#f0fdf4')),
                ('BACKGROUND', (2,0),(2,-1), colors.HexColor('#f0fdf4')),
                ('FONTNAME', (0,0),(0,-1), 'Helvetica-Bold'),
                ('FONTNAME', (2,0),(2,-1), 'Helvetica-Bold'),
                ('FONTSIZE', (0,0),(-1,-1), 10),
                ('GRID', (0,0),(-1,-1), 0.5, colors.HexColor('#d1fae5')),
                ('BOTTOMPADDING', (0,0),(-1,-1), 7),
                ('TOPPADDING', (0,0),(-1,-1), 7),
            ]))
            story.append(dr_table)
            story.append(Spacer(1, 0.1*inch))
            if doctor_review.get('report'):
                story.append(Paragraph('<b>Medical Assessment:</b>', self.body_style))
                story.append(Paragraph(doctor_review['report'].replace('\n','<br/>'), self.body_style))
            if doctor_review.get('treatment_plan'):
                story.append(Spacer(1, 0.05*inch))
                story.append(Paragraph('<b>Treatment Plan:</b>', self.body_style))
                story.append(Paragraph(doctor_review['treatment_plan'].replace('\n','<br/>'), self.body_style))
            if doctor_review.get('followup_date'):
                story.append(Spacer(1, 0.05*inch))
                story.append(Paragraph(f"<b>Follow-up Date:</b> {doctor_review['followup_date']}", self.body_style))
            story.append(Spacer(1, 0.15*inch))

        # ── Disclaimer ──
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0')))
        story.append(Spacer(1, 0.1*inch))
        disclaimer = (
            "<b>MEDICAL DISCLAIMER:</b> This report is generated using machine learning algorithms "
            "and is intended for screening purposes only. It should NOT be considered a definitive diagnosis. "
            "Always consult qualified healthcare professionals for accurate diagnosis and treatment decisions."
        )
        story.append(Paragraph(disclaimer, self.small_style))

        doc.build(story)
        return output_path


def generate_and_save_report(prediction_id, patient_data, diagnosis_data):
    generator  = DiagnosisReportGenerator()
    reports_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    filename   = f"diagnosis_report_{prediction_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    output_path = os.path.join(reports_dir, filename)
    generator.generate_diagnosis_report(patient_data, diagnosis_data, output_path)
    return output_path
