from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.pdfgen import canvas
import plotly.graph_objects as go
import io
from PIL import Image as PILImage

def create_country_report(country, insights, recommendations, df, predictions):
    """
    Generate a PDF report for a specific country's CO2 emissions.
    """
    
    filename = f"CO2_Report_{country.replace(' ', '_')}.pdf"
    doc = SimpleDocTemplate(filename, pagesize=letter)
    story = []
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#2D5016'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#4A7C59'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=11,
        leading=16,
        spaceAfter=10
    )
    
    story.append(Paragraph(f"CO2 Emission Analysis Report", title_style))
    story.append(Paragraph(f"{country}", title_style))
    story.append(Spacer(1, 0.3*inch))
    
    story.append(Paragraph("Executive Summary", heading_style))
    
    summary_text = f"""
    This report provides a comprehensive analysis of CO2 emissions for {country} based on 
    historical data from 2000 to 2023 and AI-powered predictions through 2026. Our deep learning 
    model (LSTM neural network) has analyzed emission patterns to provide insights and 
    actionable recommendations for environmental sustainability.
    """
    story.append(Paragraph(summary_text, normal_style))
    story.append(Spacer(1, 0.2*inch))
    
    story.append(Paragraph("Key Statistics", heading_style))
    
    data = [
        ['Metric', 'Value'],
        ['Latest Emission (2023)', f"{insights['latest_emission']:.2f} Million Mt"],
        ['Predicted Emission (2026)', f"{insights['predicted_2026']:.2f} Million Mt"],
        ['Historical Change (2000-2023)', f"{insights['total_change']:+.2f} Million Mt ({insights['percent_change']:+.1f}%)"],
        ['Average Emission (2000-2023)', f"{insights['avg_emission']:.2f} Million Mt"],
        ['Peak Emission', f"{insights['max_emission']:.2f} Million Mt ({insights['max_year']})"],
        ['Future Trend', insights['future_trend'].capitalize()]
    ]
    
    table = Table(data, colWidths=[3*inch, 2.5*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4A7C59')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.3*inch))
    
    story.append(Paragraph("AI-Generated Insights", heading_style))
    
    trend_word = "increased" if insights['total_change'] > 0 else "decreased"
    insight_1 = f"""
    <b>Historical Trend:</b> From 2000 to 2023, {country} has {trend_word} its CO2 emissions 
    by {abs(insights['total_change']):.2f} million metric tons ({abs(insights['percent_change']):.1f}%).
    """
    story.append(Paragraph(insight_1, normal_style))
    
    insight_2 = f"""
    <b>Future Projection:</b> Our LSTM model predicts emissions will be {insights['future_trend']} 
    by 2026, reaching {insights['predicted_2026']:.2f} million metric tons.
    """
    story.append(Paragraph(insight_2, normal_style))
    
    insight_3 = f"""
    <b>Peak Emissions:</b> The highest recorded emissions were {insights['max_emission']:.2f} 
    million metric tons in {insights['max_year']}. Current levels are 
    {abs(insights['max_emission'] - insights['latest_emission']):.2f} million metric tons 
    {'lower' if insights['latest_emission'] < insights['max_emission'] else 'higher'} than the peak.
    """
    story.append(Paragraph(insight_3, normal_style))
    story.append(Spacer(1, 0.3*inch))
    
    story.append(PageBreak())
    
    story.append(Paragraph("Actionable Recommendations", heading_style))
    
    for i, rec in enumerate(recommendations[:6], 1):
        rec_text = f"<b>{i}. {rec['title']}</b><br/>{rec['description']}"
        story.append(Paragraph(rec_text, normal_style))
        story.append(Spacer(1, 0.15*inch))
    
    story.append(Spacer(1, 0.2*inch))
    
    story.append(Paragraph("Sector-Specific Strategies", heading_style))
    
    sectors_data = [
        ['Sector', 'Key Strategies'],
        ['Transportation', 'Expand EV infrastructure, Promote public transit, Carbon taxes on fuel'],
        ['Industry', 'Carbon capture technology, Energy-efficient manufacturing, Green supply chains'],
        ['Energy', 'Transition to renewables, Smart grid systems, Phase out coal power']
    ]
    
    sectors_table = Table(sectors_data, colWidths=[1.5*inch, 4*inch])
    sectors_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4A7C59')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.lightgreen),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
    ]))
    story.append(sectors_table)
    story.append(Spacer(1, 0.3*inch))
    
    footer_text = f"""
    <i>This report was generated using advanced LSTM deep learning models trained on historical 
    CO2 emission data. The predictions are based on observed patterns and trends, and actual 
    future emissions may vary based on policy interventions and global economic conditions.</i>
    """
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph(footer_text, normal_style))
    
    doc.build(story)
    
    return filename
