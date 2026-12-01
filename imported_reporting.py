"""Printable preliminary report for a user-confirmed imported STEP shaft."""
from __future__ import annotations
from io import BytesIO
from datetime import date
from xml.sax.saxutils import escape
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table,TableStyle, Image, PageBreak, KeepTogether
from imported_analysis import ImportedCase


def _s(x, places=2):
    return f'{x:,.{places}f}' if abs(x)!=float('inf') else 'infinito'


def imported_pdf(filename: str, detection:dict, case:ImportedCase, result:dict) -> bytes:
    stream=BytesIO()
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='MdTitle',parent=styles['Title'],fontName='Helvetica-Bold',fontSize=17,
                              leading=21,textColor=colors.HexColor('#18364a'),spaceAfter=10))
    styles.add(ParagraphStyle(name='MdBody',parent=styles['BodyText'],fontSize=9,leading=13,spaceAfter=6))
    styles.add(ParagraphStyle(name='MdSmall',parent=styles['BodyText'],fontSize=8,leading=11,spaceAfter=3))
    styles.add(ParagraphStyle(name='MdH',parent=styles['Heading2'],fontSize=11,leading=14,
                              textColor=colors.HexColor('#24506d'),spaceBefore=11,spaceAfter=5))
    doc=SimpleDocTemplate(stream,pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,
          topMargin=18*mm,bottomMargin=18*mm,title='MECHDESIGN v0.6 - análisis CAD importado')
    story=[]
    def p(text,style='MdBody'):
        story.append(Paragraph(escape(str(text)),styles[style]))
    def h(text):p(text,'MdH')
    def tab(headers,rows,widths=None):
        cells=[[Paragraph(escape(str(x)),styles['MdSmall']) for x in headers]]
        cells += [[Paragraph(escape(str(x)),styles['MdSmall']) for x in row] for row in rows]
        table=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        table.setStyle(TableStyle([
          ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf1f6')),
          ('TEXTCOLOR',(0,0),(-1,0),colors.HexColor('#18364a')),
          ('GRID',(0,0),(-1,-1),.3,colors.HexColor('#c8d3dc')),
          ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),
          ('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),
          ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.append(table)
    p('MECHDESIGN  ·  INFORME PRELIMINAR', 'MdTitle')
    p(f'Archivo de referencia: {filename}  |  Fecha: {date.today().isoformat()}')
    p('AVISO: análisis nominal de viga basado en una interpretación geométrica confirmada por el usuario. '
      'NO reemplaza verificación de entallas, rodamientos, chaveteros, vibraciones ni simulación de elementos finitos.')
    h('1. Geometría importada')
    tab(['Parámetro','Resultado'],[
        ['Estado de reconocimiento',detection.get('estado','No disponible')],
        ['Longitud de cálculo',f'{_s(case.shaft.length_mm)} mm'],
        ['Diferencia de volumen CAD frente a perfil ideal',
         'No disponible' if detection.get('diferencia_volumen_pct') is None else f"{_s(detection['diferencia_volumen_pct'])} %"],
        ['Apoyo A / B',f'{_s(case.support_a_mm)} / {_s(case.support_b_mm)} mm'],
    ],[80*mm,90*mm])
    story.append(Spacer(1,6*mm))
    tab(['Tramo','Longitud (mm)','Diámetro (mm)','Kt flex. / Kts tors.'],[
        [i,_s(s.length_mm),_s(s.diameter_mm),f'{_s(s.kt_b)} / {_s(s.kt_t)}']
        for i,s in enumerate(case.profile.sections,1)],
        [19*mm,40*mm,40*mm,71*mm])
    h('2. Parámetros y cargas ingresados por el usuario')
    shaft=case.shaft
    tab(['Parámetro','Valor'],[
        ['Sut / Sy',f'{_s(shaft.sut_mpa)} / {_s(shaft.sy_mpa)} MPa'],
        ['E',f'{_s(case.criteria.young_gpa)} GPa'],
        ['Acabado / confiabilidad',f'{shaft.surface} / {shaft.reliability}'],
        ['Potencia / rpm',f'{_s(shaft.power_kw)} kW / {_s(shaft.rpm,0)} rpm'],
        ['Seguridad mínima estática / fatiga',f'{_s(shaft.target_n_static)} / {_s(shaft.target_n_fatigue)}'],
        ['Deflexión máxima admisible',f'{_s(case.criteria.max_deflection_mm,3)} mm'],
        ['Pendiente máxima admisible', 'No exigida' if case.criteria.max_slope_mrad is None
         else f'{_s(case.criteria.max_slope_mrad,3)} mrad'],
    ],[80*mm,90*mm])
    story.append(Spacer(1,5*mm))
    if shaft.loads:
        tab(['x (mm)','Fy (N)','Fz (N)'],[[_s(f.x_mm),_s(f.fy_n),_s(f.fz_n)]
              for f in shaft.loads], [45*mm,62*mm,63*mm])
    else:p('Sin fuerzas transversales; puede existir únicamente torque.')
    story.append(PageBreak())
    h('3. Resultados de evaluación')
    tab(['Magnitud','Resultado'],[
        ['Reacciones Ry A / B',f"{_s(result['reactions']['RAy_N'])} / {_s(result['reactions']['RBy_N'])} N"],
        ['Reacciones Rz A / B',f"{_s(result['reactions']['RAz_N'])} / {_s(result['reactions']['RBz_N'])} N"],
        ['Momento máximo',f"{_s(result['max_moment_nmm']/1000)} N.m"],
        ['Torque transmitido',f"{_s(result['torque_nmm']/1000)} N.m"],
        ['Factor de seguridad estático nominal',_s(result['n_static'])],
        ['Factor de seguridad por fatiga nominal',_s(result['n_fatigue'])],
        ['Deflexión máxima',f"{_s(result['max_deflection_mm'],4)} mm"],
        ['Pendiente máxima',f"{_s(result['max_slope_mrad'],3)} mrad"],
        ['Cumplimiento de criterios nominales', 'Sí' if result['passes_nominal'] else 'No'],
    ],[88*mm,82*mm])
    p('Diagramas y trazabilidad', 'MdH')
    x=result['x_mm']
    fig,axes=plt.subplots(3,1,figsize=(7.6,5.7),sharex=True,layout='constrained')
    axes[0].plot(x,result['shear_y_n'],label='Vy (N)')
    axes[0].plot(x,result['shear_z_n'],label='Vz (N)',alpha=.6)
    axes[0].set_ylabel('Cortante (N)')
    axes[1].plot(x,result['magnitude_moment_nmm']/1000,label='|M| (N·m)')
    axes[1].set_ylabel('Momento (N·m)')
    axes[2].plot(x,result['deflection_mm'],label='Deflexión resultante (mm)')
    axes[2].axhline(case.criteria.max_deflection_mm,color='#b54650',ls='--',label='Límite definido')
    axes[2].set_ylabel('Flecha (mm)');axes[2].set_xlabel('Posición sobre eje x (mm)')
    for ax in axes:
        ax.axvline(case.support_a_mm,color='#59717d',alpha=.5,ls=':')
        ax.axvline(case.support_b_mm,color='#59717d',alpha=.5,ls=':')
        ax.grid(alpha=.25);ax.legend(loc='best',fontsize=8)
    buffer=BytesIO();fig.savefig(buffer,format='png',dpi=145,bbox_inches='tight');plt.close(fig);buffer.seek(0)
    story.append(Image(buffer,width=132*mm,height=94*mm,kind='proportional'))
    h('Limitaciones y responsabilidades')
    for caveat in result['assumptions']:p('• '+caveat,'MdSmall')
    for note in detection.get('advertencias',[]):p('• Geometría: '+note,'MdSmall')
    p('La forma importada no define por sí misma los apoyos, las cargas, propiedades de material ni condiciones de servicio. '
      'La orientación Y/Z se expresa en el marco local del eje CAD. El archivo original no se modifica.','MdSmall')
    doc.build(story)
    return stream.getvalue()
