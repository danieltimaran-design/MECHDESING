"""ReportLab technical report of a stepped shaft's NOMINAL calculation."""
from __future__ import annotations
from io import BytesIO
from datetime import date
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,Spacer,Image,PageBreak
from stepped import ShaftProfile
from mechdesign_core import ShaftCase
from rigidity import RigidityCriteria


def stepped_pdf(case:ShaftCase,profile:ShaftProfile,strength:dict,rig:dict,
                criteria:RigidityCriteria,fig=None)->bytes:
    out=BytesIO()
    doc=SimpleDocTemplate(out,pagesize=A4,topMargin=1.8*cm,bottomMargin=1.7*cm,
            rightMargin=1.6*cm,leftMargin=1.6*cm)
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='MDHeading',parent=styles['Heading2'],textColor=colors.HexColor('#145076')))
    styles.add(ParagraphStyle(name='MDWarning',parent=styles['Normal'],
                              textColor=colors.HexColor('#9C321E'),spaceAfter=10,leading=14))
    def para(s):return Paragraph(s,styles['Normal'])
    def table(rows,widths):
        t=Table(rows,colWidths=widths,hAlign='LEFT',repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E3EFF7')),
             ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#B8C7D0')),
             ('VALIGN',(0,0),(-1,-1),'TOP'),('FONTSIZE',(0,0),(-1,-1),8),
             ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        return t
    s=[Paragraph('MECHDESIGN v0.5 | Eje escalonado',styles['Title']),
       para('Fecha: '+date.today().isoformat()+' | Informe preliminar académico'),
       Spacer(1,10),Paragraph('ADVERTENCIA DE ALCANCE',styles['MDHeading']),
       Paragraph('Los factores de seguridad son NOMINALES. Kt y Kts son proporcionados por el usuario, '
       'no se deducen de los radios de hombro o de las ranuras. No se verifican concentraciones reales '
       'de chavetero, rigidez local de la sección ranurada, vibraciones ni velocidad crítica. '
       'Una geometría STEP cargada NO alimenta automáticamente estos cálculos.',styles['MDWarning']),
       Paragraph('Datos del caso',styles['MDHeading']),
       table([['Longitud (mm)',f'{case.length_mm:.2f}'],
              ['Potencia / velocidad',f'{case.power_kw:.2f} kW / {case.rpm:.0f} rpm'],
              ['Sut / Sy',f'{case.sut_mpa:.2f} / {case.sy_mpa:.2f} MPa'],
              ['E / límite de flecha',f'{criteria.young_gpa:.1f} GPa / {criteria.max_deflection_mm:.3f} mm']],
             [8*cm,8*cm]),
       Paragraph('Tramos y concentraciones ingresadas',styles['MDHeading'])]
    sr=[['Tramo','x inicio','x fin','d (mm)','Kt / Kts']]
    for a,b,sect,idx in profile.spans():
        sr.append([str(idx),f'{a:.1f}',f'{b:.1f}',f'{sect.diameter_mm:.2f}',
                   f'{sect.kt_b:.2f} / {sect.kt_t:.2f}'])
    s.append(table(sr,[2*cm,3.2*cm,3.2*cm,3*cm,4.6*cm]))
    if profile.keyways:
        s.extend([Paragraph('Chaveteros (solo geometría CAD; no se deducen Kt)',styles['MDHeading'])])
        keys=[['Tramo','Offset','Long.','Ancho','Prof.']]
        for k in profile.keyways:
            keys.append([str(k.section),str(k.offset_mm),str(k.length_mm),str(k.width_mm),str(k.depth_mm)])
        s.append(table(keys,[2*cm,3.5*cm,3.5*cm,3.5*cm,3.5*cm]))
    s.extend([Paragraph('Resultados preliminares',styles['MDHeading']),
       table([['Magnitud','Resultado'],
       ['Factor mínimo estático (nominal)',f"{strength['n_static']:.3f}"],
       ['Factor mínimo fatiga (nominal)',f"{strength['n_fatigue']:.3f}"],
       ['Deflexión resultante máxima',f"{rig['max_deflection_mm']:.4f} mm"],
       ['Pendiente máxima',f"{1000*rig['max_slope_rad']:.4f} mrad"],
       ['Sección crítica nominal',f"Tramo {strength['critical']['section']}, x={strength['x_critical_mm']:.2f} mm"],
       ['Criterio de flecha', 'Cumple' if rig['pass_deflection'] else 'No cumple']],
       [8*cm,8*cm])])
    if fig is not None:
        b=BytesIO();fig.savefig(b,format='png',dpi=130,bbox_inches='tight');b.seek(0)
        s.append(PageBreak());s.append(Paragraph('Diagramas de rigidez',styles['MDHeading']))
        s.append(Image(b,width=16*cm,height=10.2*cm))
    s.append(Spacer(1,12))
    s.append(para('La selección final exige contrastar esfuerzos concentrados, radios de acuerdo, '
                  'cuñas, cojinetes, condiciones de montaje y respuesta dinámica del conjunto.'))
    doc.build(s)
    return out.getvalue()
