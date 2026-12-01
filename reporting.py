"""Gráficos e informes independientes de Streamlit para MECHDESIGN v0.3.

La revision visual no modifica el modelo mecanico de mechdesign_core.py.
"""
from __future__ import annotations

from datetime import date
from io import BytesIO
import math
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak

from mechdesign_core import ShaftCase
from rigidity import RigidityCriteria, rigidity_analysis, shear_diagrams, find_combined_diameter


def fmt(value: float, dec: int = 2) -> str:
    return '∞' if math.isinf(value) else f'{(0.0 if abs(value) < 0.5 * 10 ** (-dec) else value):,.{dec}f}'


def draw_shaft_scheme(c: ShaftCase):
    """Esquema en dos vistas de fuerzas y apoyos (NO a escala en sección)."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), layout='constrained')
    L = c.length_mm
    for ax, (component, title) in zip(axes, [('fy_n', 'Vista en el plano Y'), ('fz_n', 'Vista en el plano Z')]):
        ax.plot([0, L], [0, 0], lw=5, color='#64748b', solid_capstyle='round')
        for x, name in ((0, 'A'), (L, 'B')):
            tri = Polygon([(x, -0.12), (x - L * .018, -0.37), (x + L * .018, -0.37)],
                          closed=True, facecolor='#a3b5c9', edgecolor='#31445b')
            ax.add_patch(tri)
            ax.text(x, -.51, name, ha='center', va='center', weight='bold', fontsize=9)
        active = [(f.x_mm, getattr(f, component)) for f in c.loads if abs(getattr(f, component)) > 1e-12]
        if active:
            # Se agrupan fuerzas coincidentes para facilitar la lectura de la vista.
            grouped = {}
            for x, force in active:
                grouped[x] = grouped.get(x, 0) + force
            for j, (x, force) in enumerate(sorted(grouped.items())):
                if abs(force) < 1e-12:
                    continue
                upper = force < 0
                start = 0.9 if upper else -0.85
                ax.annotate('', xy=(x, 0.08 if upper else -0.08), xytext=(x, start),
                            arrowprops=dict(arrowstyle='-|>', color='#d97745', lw=1.8, mutation_scale=13))
                if len(grouped) <= 10:
                    offset = .10 if upper else -.11
                    ax.text(x, start + offset, f'{force:,.0f} N', ha='center',
                            va='bottom' if upper else 'top', fontsize=8, color='#9a3412')
            if len(grouped) > 10:
                ax.text(.02, .85, 'Etiquetas omitidas (>10 posiciones); revisar tabla de cargas',
                        transform=ax.transAxes, fontsize=8, color='#9a3412')
        else:
            ax.text(.5, .77, 'Sin fuerzas en este plano', transform=ax.transAxes,
                    ha='center', color='#64748b', fontsize=9)
        ax.set_xlim(-L * .1, L * 1.1)
        ax.set_ylim(-1.25, 1.25)
        ax.set_yticks([])
        ax.set_xlabel('Posición x (mm)')
        ax.set_title(title, loc='left', fontsize=10, weight='bold')
        ax.grid(axis='x', alpha=.16)
        for edge in ('top', 'left', 'right'):
            ax.spines[edge].set_visible(False)
        ax.spines['bottom'].set_color('#d1d5db')
    fig.suptitle('Esquema del eje: cargas en Y y Z (sentido positivo hacia arriba)', fontsize=11,
                 weight='bold')
    return fig


def make_plot(c: ShaftCase, data: dict):
    """Graficar planos activos, sin ejes espurios alrededor del cero."""
    x = data['x_mm']
    views = []
    if any(abs(v) > 1e-8 for v in data['mz_nmm']):
        views.append(('Mz (N·m) · fuerzas Fy', data['mz_nmm'] / 1000, '#2563eb'))
    if any(abs(v) > 1e-8 for v in data['my_nmm']):
        views.append(('My (N·m) · fuerzas Fz', data['my_nmm'] / 1000, '#9356b4'))
    if views:
        views.append(('Momento resultante |M| (N·m)', data['m_res_nmm'] / 1000, '#0d9488'))
    n = max(1, len(views))
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.7 * n), sharex=True, layout='constrained')
    axs = list(axes) if n > 1 else [axes]
    if not views:
        ax = axs[0]
        ax.plot([0, c.length_mm], [0, 0], lw=1.8, color='#94a3b8')
        ax.text(.5, .65, 'Momento flector nulo para este caso', ha='center',
                transform=ax.transAxes, fontsize=11, color='#475569')
        ax.set_ylim(-1, 1)
        ax.set_ylabel('M (N·m)')
    else:
        for ax, (label, y, color) in zip(axs, views):
            ax.plot(x, y, lw=2.2, color=color)
            ax.axhline(0, lw=.75, color='#64748b')
            ax.axvline(data['x_critical_mm'], color='#ea580c', ls='--', lw=1.2)
            ax.set_ylabel(label)
            ax.grid(alpha=.18)
            margin = max(1e-4, (max(y) - min(y)) * .12)
            ax.set_ylim(min(0, min(y)) - margin, max(0, max(y)) + margin)
    for ax in axs:
        for edge in ('top', 'right'):
            ax.spines[edge].set_visible(False)
    axs[-1].set_xlabel('Posición sobre el eje x (mm)')
    return fig


def _fig_to_image(fig, max_width_cm=16.5, max_height_cm=12.5):
    stream = BytesIO()
    fig.savefig(stream, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    stream.seek(0)
    w, h = fig.get_size_inches()
    ratio = float(h) / float(w)
    width = min(max_width_cm, max_height_cm / ratio)
    return Image(stream, width=width * cm, height=width * ratio * cm)


def to_pdf(case: ShaftCase, analysis: dict, data: dict, optimization: dict | None, fig,
           criteria: RigidityCriteria | None = None,
           rigidity: dict | None = None,
           combined: dict | None = None) -> bytes:
    """Informe técnico: datos, resistencia, rigidez y verificación combinada."""
    criteria = criteria if criteria is not None else RigidityCriteria()
    rigidity = rigidity if rigidity is not None else rigidity_analysis(case, criteria, data)
    if combined is None and optimization is not None:
        combined = find_combined_diameter(case, criteria, optimization)
    buff = BytesIO()
    doc = SimpleDocTemplate(buff, pagesize=A4, rightMargin=1.7 * cm,
                            leftMargin=1.7 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='MDTitleV2', parent=styles['Title'],
                              textColor=colors.HexColor('#173452'), fontSize=18, spaceAfter=10))
    styles.add(ParagraphStyle(name='MDHeaderV2', parent=styles['Heading2'],
                              textColor=colors.HexColor('#173452'), spaceBefore=12, spaceAfter=5))

    def table(rows):
        t = Table(rows, hAlign='LEFT', repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E9EFF7')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#173452')),
            ('GRID', (0, 0), (-1, -1), .35, colors.HexColor('#BBC6D3')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        return t

    story = [Paragraph('MECHDESIGN | Informe técnico preliminar', styles['MDTitleV2']),
             Paragraph('Versión 0.3 | Fecha: ' + date.today().strftime('%Y-%m-%d'), styles['Normal']),
             Spacer(1, 9), Paragraph('Datos de entrada', styles['MDHeaderV2'])]
    story.append(table([
        ['Parámetro', 'Valor'],
        ['L / diámetro (mm)', f'{fmt(case.length_mm)} / {fmt(case.diameter_mm)}'],
        ['Potencia (kW) / velocidad (rpm)', f'{fmt(case.power_kw)} / {fmt(case.rpm, 0)}'],
        ['Sut / Sy (MPa)', f'{fmt(case.sut_mpa)} / {fmt(case.sy_mpa)}'],
        ['Superficie', case.surface],
        ['Confiabilidad', case.reliability],
        ['Kt / Kts', f'{fmt(case.kt_b)} / {fmt(case.kt_t)}'],
        ['q / qs', f'{fmt(case.q_b)} / {fmt(case.q_t)}'],
        ['n requerido estático / fatiga', f'{fmt(case.target_n_static)} / {fmt(case.target_n_fatigue)}'],
        ['E (GPa) / deflexión límite (mm)',
         f'{fmt(criteria.young_gpa)} / {fmt(criteria.max_deflection_mm, 3)}'],
        ['Pendiente límite (mrad)',
         fmt(criteria.max_slope_mrad, 3) if criteria.max_slope_mrad is not None else 'No exigida'],
    ]))
    story.append(Paragraph('Cargas puntuales', styles['MDHeaderV2']))
    if case.loads:
        story.append(table([['x (mm)', 'Fy (N)', 'Fz (N)']] + [
            [fmt(f.x_mm), fmt(f.fy_n), fmt(f.fz_n)] for f in case.loads]))
    else:
        story.append(Paragraph('No se ingresaron cargas transversales.', styles['Normal']))
    story.append(Paragraph('Resultados del eje actual', styles['MDHeaderV2']))
    diameter = ('No calculado' if optimization is None else
                (fmt(optimization['min_diameter_mm']) if optimization['feasible'] else 'No factible'))
    story.append(table([
        ['Indicador', 'Resultado'],
        ['RAy / RBy (N)', f"{fmt(data['reactions']['RAy_N'])} / {fmt(data['reactions']['RBy_N'])}"],
        ['RAz / RBz (N)', f"{fmt(data['reactions']['RAz_N'])} / {fmt(data['reactions']['RBz_N'])}"],
        ['Momento máximo (N m)', fmt(analysis['m_nmm'] / 1000)],
        ['Sección crítica x (mm)', fmt(analysis['x_critical_mm'])],
        ['Torque (N m)', fmt(analysis['torque_nmm'] / 1000)],
        ['Límite de fatiga Se (MPa)', fmt(analysis['se_mpa'])],
        ['Von Mises (MPa)', fmt(analysis['sigma_vm_mpa'])],
        ['Seguridad estática / requerida', f"{fmt(analysis['n_static'])} / {fmt(case.target_n_static)}"],
        ['Seguridad fatiga / requerida', f"{fmt(analysis['n_fatigue'])} / {fmt(case.target_n_fatigue)}"],
        ['¿Cumple ambas condiciones de resistencia?', 'SÍ' if analysis['passes_both'] else 'NO'],
        ['Diámetro mínimo por resistencia (mm)', diameter],
    ]))
    story.append(Paragraph('Rigidez y dimensionamiento combinado', styles['MDHeaderV2']))
    diameter_comb = ('No calculado' if combined is None else
                     (fmt(combined['min_diameter_mm']) if combined['feasible'] else 'No factible'))
    story.append(table([
        ['Indicador', 'Resultado'],
        ['Inercia I (mm4)', fmt(rigidity['inertia_mm4'])],
        ['Deflexión máxima (mm)', fmt(rigidity['max_deflection_mm'], 4)],
        ['Posición de deflexión máxima (mm)', fmt(rigidity['x_max_deflection_mm'])],
        ['Pendiente máxima (mrad)', fmt(1000 * rigidity['max_slope_rad'], 4)],
        ['Cumple deflexión / pendiente',
         ('SÍ' if rigidity['pass_deflection'] else 'NO') + ' / ' +
         (('SÍ' if rigidity['pass_slope'] else 'NO') if criteria.max_slope_mrad is not None else 'No exigida')],
        ['Cumple resistencia + rigidez',
         'SÍ' if analysis['passes_both'] and rigidity['passes_rigidity'] else 'NO'],
        ['Diámetro mínimo combinado (mm)', diameter_comb],
    ]))
    scheme = draw_shaft_scheme(case)
    try:
        story.append(KeepTogether([Paragraph('Esquema de fuerzas y apoyos', styles['MDHeaderV2']),
                                   _fig_to_image(scheme, max_height_cm=8.2)]))
    finally:
        plt.close(scheme)
    story.append(KeepTogether([Paragraph('Diagramas de momentos', styles['MDHeaderV2']),
                               _fig_to_image(fig, max_height_cm=7.4)]))
    story.append(PageBreak())
    story.append(Paragraph('Cortante y deformada del eje', styles['MDHeaderV2']))
    sh_fig = make_shear_plot(case, shear_diagrams(case))
    try:
        story.append(_fig_to_image(sh_fig, max_height_cm=8.2))
    finally:
        plt.close(sh_fig)
    rig_fig = make_rigidity_plot(case, rigidity)
    try:
        story.append(_fig_to_image(rig_fig, max_height_cm=11.2))
    finally:
        plt.close(rig_fig)
    story.append(Paragraph('Modelo y limitaciones', styles['MDHeaderV2']))
    story.append(Paragraph(
        'Eje macizo, circular, de diámetro constante y simplemente apoyado; cargas puntuales '
        'en Y y Z, flexión alternante por rotación y torque constante de valor medio. '
        'Se usa Goodman modificado y corrección de Marin para fatiga, así como von Mises '
        'para la revisión estática. Se consideran Kt/Kts introducidos por el usuario.', styles['Normal']))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        'Se estima la deformación con Euler-Bernoulli, EI constante, apoyos indeformables '
        'y desplazamiento cero en ambos extremos. No se comprueban velocidad crítica, rodamientos, geometría real de '
        'chaveteros, carga axial, cargas distribuidas ni variación del torque. La masa estimada '
        'utiliza 7850 kg/m3. El diámetro mínimo es teórico, limitado al intervalo del modelo '
        'y no constituye una dimensión comercial certificada. Las propiedades del material '
        'deben verificarse con documentación del proveedor. El límite de deflexión y el eventual '
        'límite de pendiente son criterios de entrada del usuario, no valores universales. '
        'No se evalúa giro por torsión, alineación de cojinetes ni flexibilidad de apoyos. '
        'Uso académico, no certifica seguridad.',
        styles['Normal']))
    story.append(Paragraph('Base analítica', styles['MDHeaderV2']))
    story.append(Paragraph(
        'I = pi*d^4/64. En cada plano: E*I*d2v/dx2 = M(x), con v(0)=v(L)=0. '
        'Para fuerzas puntuales, se integran analíticamente los tramos y se localizan '
        'los extremos de la magnitud vectorial de v y de la pendiente. '
        'El dimensionamiento combinado exige cumplir los factores de seguridad '
        'más el límite de deflexión (y, cuando se solicita, pendiente). '
        'En este modelo la flecha y la pendiente escalan con 1/d^4.', styles['Normal']))
    doc.build(story)
    return buff.getvalue()


def make_shear_plot(c: ShaftCase, shears: dict):
    """Diagramas de cortante escalonados, con saltos en posiciones exactas."""
    x = shears['x_knots_mm']
    views = []
    if any(abs(v) > 1e-8 for v in shears['vy_n']):
        views.append(('Vy (N) · fuerzas Fy', shears['vy_n'], '#2563eb'))
    if any(abs(v) > 1e-8 for v in shears['vz_n']):
        views.append(('Vz (N) · fuerzas Fz', shears['vz_n'], '#9356b4'))
    fig, axes = plt.subplots(max(1, len(views)), 1, figsize=(10, 2.8 * max(1, len(views))),
                             sharex=True, layout='constrained')
    axes = list(axes) if len(views) > 1 else [axes]
    if views:
        for ax, (label, y, color) in zip(axes, views):
            # The last y value extends to B; support reaction closes the
            # diagram immediately to the right of B.
            values = list(y) + [y[-1]]
            ax.step(x, values, where='post', linewidth=2.1, color=color)
            ax.axhline(0, linewidth=.8, color='#64748b')
            ax.grid(alpha=.18)
            ax.set_ylabel(label)
            ax.set_xlim(0, c.length_mm)
    else:
        ax = axes[0]
        ax.plot([0, c.length_mm], [0, 0], color='#94a3b8')
        ax.text(.5, .65, 'Cortante nulo entre apoyos', transform=ax.transAxes,
                ha='center', color='#475569')
        ax.set_ylim(-1, 1)
        ax.set_ylabel('V (N)')
    for ax in axes:
        for edge in ('top', 'right'):
            ax.spines[edge].set_visible(False)
    axes[-1].set_xlabel('Posición x (mm)')
    return fig


def make_rigidity_plot(c: ShaftCase, rigidity: dict):
    """Components and resultant magnitudes of deflection and slope."""
    x = rigidity['x_mm']
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, layout='constrained')
    ax = axes[0]
    if rigidity['max_deflection_mm'] > 1e-12:
        ax.plot(x, rigidity['vy_mm'], color='#2563eb', lw=1.9, label='Desplazamiento Y')
        ax.plot(x, rigidity['vz_mm'], color='#9356b4', lw=1.9, label='Desplazamiento Z')
        ax.plot(x, rigidity['v_res_mm'], color='#0d9488', lw=2.2, label='|Deflexión|')
        ax.axhline(rigidity['deflection_limit_mm'], ls='--', lw=1.2, color='#dc2626',
                   label='Máximo admisible')
        ax.axvline(rigidity['x_max_deflection_mm'], ls=':', color='#475569', lw=1.0)
    else:
        ax.plot(x, np.zeros_like(x), color='#94a3b8')
        ax.text(.5, .65, 'No existe flexión transversal', transform=ax.transAxes,
                ha='center', color='#475569')
    ax.axhline(0, color='#64748b', lw=.7)
    ax.set_ylabel('Deflexión (mm)')
    if rigidity['max_deflection_mm'] > 1e-12:
        ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=.2)

    ax = axes[1]
    if rigidity['max_slope_rad'] > 1e-12:
        ax.plot(x, 1000 * rigidity['slope_y_rad'], color='#2563eb', lw=1.9,
                label='Pendiente Y')
        ax.plot(x, 1000 * rigidity['slope_z_rad'], color='#9356b4', lw=1.9,
                label='Pendiente Z')
        ax.plot(x, 1000 * rigidity['slope_res_rad'], color='#0d9488', lw=2.2,
                label='|Pendiente|')
        if rigidity['slope_limit_mrad'] is not None:
            ax.axhline(rigidity['slope_limit_mrad'], color='#dc2626', lw=1.2,
                       ls='--', label='Máximo admisible')
        ax.legend(loc='best', fontsize=8)
    else:
        ax.plot(x, np.zeros_like(x), color='#94a3b8')
    ax.axhline(0, color='#64748b', lw=.7)
    ax.set_ylabel('Pendiente (mrad)')
    ax.set_xlabel('Posición x (mm)')
    ax.grid(alpha=.2)
    for ax in axes:
        for edge in ('top', 'right'):
            ax.spines[edge].set_visible(False)
    return fig
