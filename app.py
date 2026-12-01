"""MECHDESIGN v0.6 — diseño manual o parametrización de eje STEP importado."""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import json
import math
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from mechdesign_core import (PointForce, ShaftCase, SURFACES, RELIABILITY,
                             diagrams, evaluate, find_minimum_diameter,
                             D_MIN_MM, D_MAX_MM)
from rigidity import (RigidityCriteria, rigidity_analysis, shear_diagrams,
                      find_combined_diameter)
from reporting import (draw_shaft_scheme, make_plot, make_shear_plot,
                       make_rigidity_plot, to_pdf, fmt)
from cad3d import (ShaftGeometry, make_cad_figure, binary_stl,
                   stepped_shaft_mesh, stl_from_mesh, stepped_cad_figure)
from stepped import (Section, Keyway, ShaftProfile, validate_profile, stepped_strength,
                     stepped_rigidity, scale_requirement)
from stepped_report import stepped_pdf
from cad_exchange import (cadquery_available, build_brep, brep_to_mesh, export_step,
                          export_stl_exact)
from cad_workflow import render_cad_workflow

st.set_page_config(page_title='MECHDESIGN v0.6 | Diseño de ejes', page_icon='⚙️', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1320px; padding-top: 1.65rem; padding-bottom: 2.2rem;}
h1 {letter-spacing: -0.045em;}
[data-testid="stMetricValue"] {font-size: 1.72rem;}
[data-testid="stMetricLabel"] {font-size: .88rem;}
</style>''', unsafe_allow_html=True)

st.title('⚙️ MECHDESIGN')
st.caption('Proyecto Integrador | Diseño preliminar de ejes e importación STEP parametrizada · Versión 0.6')
st.info('Dos modos: diseño manual (dos apoyos extremos) o STEP importado (dos apoyos configurables, también con voladizos). '
        'Evaluación nominal Goodman/von Mises y rigidez Euler-Bernoulli. '
        'Los chaveteros y hombros no quedan verificados automáticamente; '
        'no se comprueban vibraciones ni velocidad crítica.', icon='ℹ️')

st.markdown('### Modo de trabajo')
work_mode = st.radio('Elige cómo empezar', ['Diseñar un eje manualmente', '📥 Importar y analizar un STEP'],
                     horizontal=True, key='md06_work_mode')
if work_mode.startswith('📥'):
    render_cad_workflow()
    st.stop()


with st.sidebar:
    st.header('Configuración del caso')
    st.subheader('1 · Geometría y servicio')
    geometry_mode = st.radio('Tipo de geometría', ['Eje uniforme', 'Eje escalonado'],
                             horizontal=False)
    if geometry_mode == 'Eje uniforme':
        L = st.number_input('Distancia entre apoyos L (mm)', min_value=10.0,
                            value=1000.0, step=50.0)
        d = st.number_input('Diámetro actual d (mm)', min_value=D_MIN_MM,
                            max_value=D_MAX_MM, value=30.0, step=1.0)
    else:
        st.caption('La longitud total y los diámetros se definen en la tabla de tramos.')
        L, d = 1000., 30.

    power = st.number_input('Potencia transmitida (kW)', min_value=0.0,
                            value=3.0, step=.25)
    rpm = st.number_input('Velocidad de giro (rpm)', min_value=1.0,
                          value=1500.0, step=50.0)
    st.divider()
    st.subheader('2 · Propiedades del material')
    st.caption('Datos ilustrativos para acero AISI 1045 en condición de suministro especificada. '
               'Confirma propiedades mediante ficha técnica o certificado del proveedor.')
    sut = st.number_input('Resistencia última Sut (MPa)', min_value=1.0,
                          value=625.0, step=10.0)
    sy = st.number_input('Límite de fluencia Sy (MPa)', min_value=1.0,
                         value=530.0, step=10.0)
    E_gpa = st.number_input('Módulo de Young E (GPa)', min_value=1.0,
                            value=200.0, step=5.0,
                            help='Valor de ejemplo; verificar módulo del material utilizado.')
    surface = st.selectbox('Acabado superficial', list(SURFACES), index=1)
    reliability = st.selectbox('Confiabilidad (factor de Marin)', list(RELIABILITY), index=3)
    st.divider()
    st.subheader('3 · Concentraciones')
    kt_b = st.number_input('Kt para flexión', min_value=1.0, value=1.0, step=.1)
    kt_t = st.number_input('Kts para torsión', min_value=1.0, value=1.0, step=.1)
    q_b = st.slider('Sensibilidad a entalla q', 0.0, 1.0, 1.0, .05)
    q_t = st.slider('Sensibilidad a entalla qs', 0.0, 1.0, 1.0, .05)
    st.caption('En eje uniforme se aplican Kt/Kts globales. En eje escalonado, '
               'cada tramo tiene sus Kt/Kts de entrada. No se obtienen '
               'automáticamente de radios ni de chaveteros.')
    st.divider()
    st.subheader('4 · Criterios de aceptación')
    target_nf = st.number_input('n mínimo por fatiga', min_value=.1, value=1.8, step=.1)
    target_ns = st.number_input('n mínimo estático', min_value=.1, value=1.5, step=.1)
    delta_limit = st.number_input('Deflexión resultante máxima admisible (mm)',
                                  min_value=0.001, value=0.500, step=.100,
                                  format='%.3f',
                                  help='0.500 mm es solo un ejemplo, NO un límite universal.')
    use_slope_limit = st.checkbox('Exigir también un límite de pendiente', value=False)
    slope_limit = None
    if use_slope_limit:
        slope_limit = st.number_input('Pendiente resultante máxima (mrad)',
                                      min_value=0.01, value=2.00, step=.25,
                                      format='%.2f')
    st.caption('Estos límites deben justificarse según el servicio, '
               'rodamientos, acoplamientos y especificaciones de la máquina.')

# Editor geométrico: las longitudes de tramo definen L en modo escalonado.
profile = None
if geometry_mode == 'Eje escalonado':
    st.subheader('Editor paramétrico de ejes escalonados')
    st.write('Agrega o elimina tramos consecutivos. Los apoyos se suponen en los extremos. '
             'Los valores Kt/Kts son **datos del usuario**, no se calculan a partir del CAD.')
    default_sections = pd.DataFrame([
        {'Longitud (mm)': 250., 'Diámetro (mm)': 40., 'Kt flexión': 1.0, 'Kts torsión': 1.0},
        {'Longitud (mm)': 500., 'Diámetro (mm)': 30., 'Kt flexión': 1.0, 'Kts torsión': 1.0},
        {'Longitud (mm)': 250., 'Diámetro (mm)': 40., 'Kt flexión': 1.0, 'Kts torsión': 1.0},
    ])
    segments_df = st.data_editor(default_sections, key='md05_sections',
                    use_container_width=True, num_rows='dynamic', hide_index=True)
    st.markdown('#### Chaveteros opcionales (extremos cuadrados, modelo preliminar)')
    enable_keys = st.checkbox('Añadir chaveteros al modelo CAD', value=False)
    keys_df = None
    if enable_keys:
        keys_df = st.data_editor(pd.DataFrame([{'Tramo': 2, 'Desde inicio tramo (mm)': 100.,
                  'Longitud (mm)': 150., 'Ancho (mm)': 8., 'Profundidad (mm)': 3.,
                  'Ángulo (°)': 0.}]), key='md05_keyways', num_rows='dynamic',
                  hide_index=True,use_container_width=True)
    try:
        if segments_df.empty or segments_df.isna().any().any():
            raise ValueError('La tabla de tramos está vacía o contiene celdas vacías.')
        sections = tuple(Section(float(row['Longitud (mm)']), float(row['Diámetro (mm)']),
                                 float(row['Kt flexión']),float(row['Kts torsión']))
                         for _,row in segments_df.iterrows())
        keyways=[]
        if enable_keys and keys_df is not None:
            if keys_df.isna().any().any():
                raise ValueError('Hay celdas vacías en la tabla de chaveteros.')
            for _,row in keys_df.iterrows():
                section_number=float(row['Tramo'])
                if not section_number.is_integer(): raise ValueError('Tramo de chavetero debe ser entero.')
                keyways.append(Keyway(int(section_number),float(row['Desde inicio tramo (mm)']),
                              float(row['Longitud (mm)']),float(row['Ancho (mm)']),
                              float(row['Profundidad (mm)']),float(row['Ángulo (°)'])))
        profile = ShaftProfile(sections,tuple(keyways))
        validate_profile(profile)
        L=profile.length_mm
        d=profile.min_diameter_mm
        st.caption(f'Longitud total: **{L:.2f} mm** · Diámetro mínimo: **{d:.2f} mm** · '
                   f'Diámetro máximo: **{profile.max_diameter_mm:.2f} mm**')
        if len(profile.sections)>1:
            st.warning('Una discontinuidad de diámetro genera concentración de esfuerzos. '
                       'Kt/Kts = 1 no es una comprobación de la entalla. '
                       'Las verificaciones por tramos son NOMINALES hasta aportar factores justificados.')
        if profile.keyways:
            st.warning('La geometría CAD incluye chaveteros, pero el cálculo no descuenta '
                       'su área ni estima Kt/Kts de la ranura. No se certifican esas secciones.')
    except (ValueError,TypeError) as exc:
        st.error(f'Corrige la geometría escalonada: {exc}')
        st.stop()

st.subheader('Definición de cargas')
st.write('Ingresa fuerzas puntuales sobre **0 ≤ x ≤ L**. Las fuerzas se especifican '
         'con signo en Y y Z, y puedes agregar o eliminar filas.')
loads_df = st.data_editor(
    pd.DataFrame([{'x (mm)': 500.0, 'Fy (N)': -1000.0, 'Fz (N)': 0.0}]),
    key='loads_table_v03', num_rows='dynamic', use_container_width=True,
    hide_index=True,
    column_config={
        'x (mm)': st.column_config.NumberColumn('x (mm)', format='%.1f'),
        'Fy (N)': st.column_config.NumberColumn('Fy (N)', format='%.1f'),
        'Fz (N)': st.column_config.NumberColumn('Fz (N)', format='%.1f'),
    },
)

try:
    force_inputs = []
    for idx, row in loads_df.iterrows():
        if row.isna().any():
            raise ValueError(f'La fila {idx + 1} de cargas tiene celdas vacías.')
        force_inputs.append(PointForce(float(row['x (mm)']),
                                       float(row['Fy (N)']), float(row['Fz (N)'])))
    case = ShaftCase(length_mm=L, diameter_mm=d, loads=tuple(force_inputs),
                     power_kw=power, rpm=rpm, sut_mpa=sut, sy_mpa=sy,
                     surface=surface, reliability=reliability,
                     kt_b=kt_b, kt_t=kt_t, q_b=q_b, q_t=q_t,
                     target_n_fatigue=target_nf, target_n_static=target_ns)
    criteria = RigidityCriteria(young_gpa=E_gpa,
                                max_deflection_mm=delta_limit,
                                max_slope_mrad=slope_limit)
    data = diagrams(case)
    analysis = (evaluate(case, data) if profile is None
                else stepped_strength(case, profile, data))
    rig = (rigidity_analysis(case, criteria, data) if profile is None
           else stepped_rigidity(case, profile, criteria, mechanics=data))
    shears = shear_diagrams(case)
    opt_strength = None
    opt_combined = None
    if profile is None and (data['m_critical_nmm'] > 0 or data['torque_nmm'] > 0):
        opt_strength = find_minimum_diameter(case)
        opt_combined = find_combined_diameter(case, criteria, opt_strength)
except (ValueError, OverflowError, FloatingPointError) as exc:
    st.error(f'No es posible evaluar el caso. Revisa los datos: {exc}')
    st.stop()

st.subheader('Indicadores del eje actual')
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric('Momento máximo', f"{fmt(analysis['m_nmm'] / 1000)} N·m")
m2.metric('Torque', f"{fmt(analysis['torque_nmm'] / 1000)} N·m")
m3.metric('Seguridad estática', fmt(analysis['n_static']))
m4.metric('Seguridad por fatiga', fmt(analysis['n_fatigue']))
m5.metric('Deflexión máxima', f"{fmt(rig['max_deflection_mm'], 3)} mm")

if profile is not None:
    st.warning('**Índices preliminares por tramos.** No se valida el diseño completo: '
               'Kt/Kts de los hombros, radios, chaveteros y cargas reales requieren comprobación.')
elif analysis['passes_both'] and rig['passes_rigidity']:
    st.success('El diámetro actual CUMPLE los objetivos de resistencia y rigidez definidos '
               'por el usuario. La revisión dinámica y otros controles siguen pendientes.', icon='✅')
elif analysis['passes_both']:
    st.warning('El eje cumple resistencia, pero NO cumple la rigidez especificada. '
               'Revisa la deformación y el dimensionamiento combinado.', icon='⚠️')
elif rig['passes_rigidity']:
    st.warning('El eje cumple rigidez, pero NO cumple los factores de seguridad especificados.', icon='⚠️')
else:
    st.error('El eje NO cumple simultáneamente los objetivos de resistencia y rigidez.', icon='❌')

tab_scheme, tab_3d, tab_moments, tab_rigidity, tab_diameters, tab_pdf = st.tabs([
    '📐 Esquema y apoyos', '🧊 Modelo CAD 3D', '📊 Cortante y momentos',
    '📏 Rigidez y deformada', '🔍 Dimensionar y comparar', '📄 Informe técnico',
])

with tab_scheme:
    st.markdown('### Esquema del eje')
    st.caption('Vista esquemática en los planos de carga, sección transversal sin escala.')
    if profile is None:
        fig_scheme = draw_shaft_scheme(case)
    else:
        fig_scheme,ax = plt.subplots(figsize=(11,2.8),layout='constrained')
        for start,end,section,idx in profile.spans():
            ax.fill_between([start,end],[-section.diameter_mm/2]*2,
                            [section.diameter_mm/2]*2,alpha=.7,
                            label=f'Tramo {idx}: Ø{section.diameter_mm:g} mm')
        ax.axvline(0,color='#0f6c8e');ax.axvline(L,color='#0f6c8e')
        ax.set_xlim(-.03*L,1.03*L)
        ax.set_xlabel('Posición axial X (mm)');ax.set_ylabel('Radio Y (mm)')
        ax.grid(alpha=.18);ax.legend(loc='upper center',fontsize=8,ncol=3)
    st.pyplot(fig_scheme, use_container_width=True)
    plt.close(fig_scheme)
    st.markdown('### Reacciones en los apoyos')
    rows_reactions = [
        {'Apoyo': 'A', 'Ry (N)': data['reactions']['RAy_N'],
         'Rz (N)': data['reactions']['RAz_N']},
        {'Apoyo': 'B', 'Ry (N)': data['reactions']['RBy_N'],
         'Rz (N)': data['reactions']['RBz_N']},
    ]
    st.dataframe(pd.DataFrame(rows_reactions), hide_index=True, use_container_width=True)
    st.caption(f"Sección crítica {'nominal' if profile is not None else 'de momento'}: x = {fmt(analysis['x_critical_mm'])} mm desde A.")

with tab_3d:
    st.markdown('### Modelo 3D interactivo del eje')
    st.write('Gira el eje arrastrando y acerca con la rueda. '
             'La forma responde a los datos del eje uniforme o a la tabla de tramos.')
    ca, cb, cc = st.columns([1.2, 1.1, 1.3])
    with ca:
        cad_view = st.toggle('Vista CAD (diámetro ampliado visualmente)', value=True,
                             help='La vista ajusta la proporción de los ejes de pantalla. '
                                  'Las dimensiones y el STL siempre son reales.')
    with cb:
        show_forces_3d = st.checkbox('Mostrar fuerzas', value=True)
        show_supports_3d = st.checkbox('Mostrar apoyos', value=True)
    with cc:
        show_critical_3d = st.checkbox('Marcar sección crítica', value=True)
        resolution_3d = st.select_slider('Calidad de la malla', options=[32, 64, 96, 128], value=96)
    if profile is None:
        geom = ShaftGeometry(length_mm=L, diameter_mm=d, facets=resolution_3d)
        figure_3d = make_cad_figure(geom, case.loads, analysis['x_critical_mm'],
                                    show_forces=show_forces_3d,
                                    show_supports=show_supports_3d,
                                    show_critical=show_critical_3d,
                                    cad_view=cad_view)
        st.plotly_chart(figure_3d, use_container_width=True,
                        config={'displaylogo': False, 'scrollZoom': True})
        st.download_button('📦 Descargar STL del eje uniforme',data=binary_stl(geom),
                           file_name=f'MECHDESIGN_eje_L{L:g}_d{d:g}_mm.stl',mime='model/stl')
        st.caption('Eje macizo, sin ranuras, archivo STL triangulado en mm. '
                   'La vista CAD puede exagerar el diámetro únicamente en pantalla.')
        if cadquery_available():
            try:
                unif_profile=ShaftProfile((Section(L,d),))
                st.download_button('⬇️ Exportar eje uniforme STEP',export_step(unif_profile),
                                   file_name='MECHDESIGN_eje_uniforme.step',mime='application/step')
            except Exception as exc:
                st.warning(f'No fue posible generar el STEP: {exc}')
    else:
        true_cutout = bool(profile.keyways and cadquery_available())
        preview_mesh=None
        if true_cutout:
            try:
                preview_mesh=brep_to_mesh(build_brep(profile))
            except Exception as exc:
                st.warning(f'No se pudo construir el corte de chavetero: {exc}')
                true_cutout=False
        figure_3d=stepped_cad_figure(profile,resolution_3d,
                         loads=case.loads if show_forces_3d else (),
                         critical_x_mm=analysis['x_critical_mm'] if show_critical_3d else None,
                         cad_view=cad_view,mesh_override=preview_mesh,
                         show_supports=show_supports_3d)
        st.plotly_chart(figure_3d,use_container_width=True,
                        config={'displaylogo':False,'scrollZoom':True})
        st.caption('Modelo 3D con hombros a 90°. Sin filetes de acuerdo. '
                   + ('Ranuras físicas aplicadas por operaciones booleanas CadQuery.' if true_cutout
                      else 'Vista sin rebajes físicos de chavetero (instala CadQuery para activarlos).'))
        s1,s2,s3=st.columns(3)
        s1.metric('Longitud',f'{profile.length_mm:.2f} mm')
        s2.metric('Ø máx.',f'{profile.max_diameter_mm:.2f} mm')
        s3.metric('Volumen ideal',f'{profile.volume_mm3/1000:,.2f} cm³')
        try:
            if true_cutout:
                output_stl=export_stl_exact(profile)
            else:
                v,faces=stepped_shaft_mesh(profile,resolution_3d)
                output_stl=stl_from_mesh(v,faces)
            st.download_button('📦 Descargar STL escalonado',output_stl,
                       file_name='MECHDESIGN_eje_escalonado_mm.stl',mime='model/stl',
                       help='Si CadQuery no está disponible, el STL NO incluye chaveteros.')
        except Exception as exc:
            st.error(f'No se pudo exportar STL: {exc}')
        if cadquery_available():
            try:
                st.download_button('⬇️ Exportar sólido STEP con escalones y ranuras',
                     export_step(profile),file_name='MECHDESIGN_eje_escalonado.step',
                     mime='application/step')
            except Exception as exc:
                st.error(f'Error de exportación STEP: {exc}')
        else:
            st.info('La exportación STEP y las ranuras físicas requieren CadQuery (opcional). '
                    'El visor escalonado y el STL básico funcionan sin esa librería.')
        st.download_button('📋 Guardar dimensiones de tramos (JSON)',
            json.dumps({'tramos':[{'longitud_mm':v.length_mm,'diametro_mm':v.diameter_mm,
                          'kt':v.kt_b,'kts':v.kt_t} for v in profile.sections],
                        'chaveteros':[vars(k) for k in profile.keyways]},
                        ensure_ascii=False,indent=2).encode('utf-8'),
            file_name='MECHDESIGN_perfil_escalonado.json',mime='application/json')

with tab_moments:
    st.markdown('### Diagramas de fuerza cortante')
    fig_shear = make_shear_plot(case, shears)
    st.pyplot(fig_shear, use_container_width=True)
    plt.close(fig_shear)
    st.markdown('### Diagramas de momentos flectores')
    fig_moments = make_plot(case, data)
    st.pyplot(fig_moments, use_container_width=True)
    plt.close(fig_moments)
    st.markdown('### Evaluación de resistencia')
    items = [
        ('Límite de fatiga corregido Se', f"{fmt(analysis['se_mpa'])} MPa"),
        ('Esfuerzo alternante equivalente', f"{fmt(analysis['sigma_a_equiv_mpa'])} MPa"),
        ('Esfuerzo medio equivalente', f"{fmt(analysis['sigma_m_equiv_mpa'])} MPa"),
        ('Von Mises estático', f"{fmt(analysis['sigma_vm_mpa'])} MPa"),
        ('Factor superficial ka', fmt(analysis['ka'], 3)),
        ('Factor de tamaño kb', fmt(analysis['kb'], 3)),
        ('Factor de confiabilidad ke', fmt(analysis['ke'], 3)),
        ('Concentración en fatiga Kf / Kfs',
         f"{fmt(analysis['kf'])} / {fmt(analysis['kfs'])}"),
    ]
    st.dataframe(pd.DataFrame(items, columns=['Magnitud', 'Resultado']),
                 hide_index=True, use_container_width=True)
    st.caption('Fatiga: Goodman modificado, flexión alternante y torsión media. '
               'Estática: von Mises con Kt/Kts suministrados.')
    if profile is not None:
        st.markdown('#### Resultados nominales por sección y posición candidata')
        positions = pd.DataFrame(analysis['rows'])
        st.dataframe(positions[['section','x_mm','diameter_mm','m_nmm','n_static','n_fatigue']],
                     use_container_width=True,hide_index=True)
        st.warning('La sección nominal crítica NO equivale a una verificación de entalla. '
                   'Kt/Kts reales en hombros/chaveteros deben justificarse por separado.')

with tab_rigidity:
    st.markdown('### Curvas de desplazamiento y pendiente')
    st.caption('Euler-Bernoulli con apoyos de desplazamiento nulo. '
               + ('I(x) constante para eje uniforme.' if profile is None else
                  'I(x) por tramos; integración numérica de máximos. '
                  'No incorpora reducción local de I por chavetero.'))
    fig_rig = make_rigidity_plot(case, rig)
    st.pyplot(fig_rig, use_container_width=True)
    plt.close(fig_rig)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric('Deflexión resultante máx.', f"{fmt(rig['max_deflection_mm'], 4)} mm")
    r2.metric('Posición de deflexión máx.', f"{fmt(rig['x_max_deflection_mm'], 1)} mm")
    r3.metric('Pendiente resultante máx.', f"{fmt(1000 * rig['max_slope_rad'], 3)} mrad")
    r4.metric('Momento de inercia I', (f"{fmt(rig['inertia_mm4'], 1)} mm⁴" if profile is None else 'Variable I(x)'))
    checks = [
        {'Requisito': 'Deflexión resultante', 'Calculado': f"{fmt(rig['max_deflection_mm'], 4)} mm",
         'Máximo admisible': f'{fmt(delta_limit, 3)} mm',
         'Cumple': 'Sí' if rig['pass_deflection'] else 'No'},
        {'Requisito': 'Pendiente resultante', 'Calculado': f"{fmt(1000 * rig['max_slope_rad'], 4)} mrad",
         'Máximo admisible': f'{fmt(slope_limit, 3)} mrad' if slope_limit is not None else 'No exigido',
         'Cumple': ('Sí' if rig['pass_slope'] else 'No') if slope_limit is not None else 'No aplica'},
    ]
    st.dataframe(pd.DataFrame(checks), hide_index=True, use_container_width=True)
    st.latex(r'I(x)=\frac{\pi d(x)^4}{64},\quad EI(x)\,v_y^{\prime\prime}=M_z,\quad EI(x)\,v_z^{\prime\prime}=M_y')
    st.caption('La escala de pendientes se expresa en mrad: 1 mrad = 0,001 rad. '
               'No se incluyen flechas de los apoyos, flexibilidad de rodamientos '
               'ni giro torsional. La magnitud resultante combina ambos planos.')

with tab_diameters:
    if profile is not None:
        st.markdown('### Escalado preliminar de diámetros de todos los tramos')
        st.warning('Se modifican simultáneamente los diámetros, manteniendo longitudes y Kt/Kts '
                   'suministrados. No se optimizan chaveteros, hombros, radios ni manufactura.')
        if data['m_critical_nmm'] or data['torque_nmm']:
            if st.button('Calcular factor de escala mínimo nominal'):
                try:
                    opt_step = scale_requirement(case,profile,criteria)
                    if opt_step['feasible']:
                        st.metric('Multiplicador de diámetros',f"{opt_step['scale']:.3f} ×")
                        st.dataframe(pd.DataFrame([{'Tramo':i,
                          'Ø propuesto (mm)':sec.diameter_mm} for i,sec in
                          enumerate(opt_step['profile'].sections,1)]),
                          hide_index=True,use_container_width=True)
                        st.caption('Resultado de sensibilidad, no validación final del diseño.')
                    else:
                        st.warning(opt_step['message'])
                except Exception as exc:
                    st.error(f'No se pudo dimensionar el perfil: {exc}')
        st.markdown('### Condiciones nominales del perfil actual')
        st.dataframe(pd.DataFrame([{'Criterio':'Seguridad estática',
              'Calculado':analysis['n_static'],'Objetivo':case.target_n_static,
              'Cumple':'Sí' if analysis['passes_static'] else 'No'},
            {'Criterio':'Seguridad fatiga','Calculado':analysis['n_fatigue'],
              'Objetivo':case.target_n_fatigue,
              'Cumple':'Sí' if analysis['passes_fatigue'] else 'No'},
            {'Criterio':'Flecha (mm)','Calculado':rig['max_deflection_mm'],
              'Objetivo':criteria.max_deflection_mm,
              'Cumple':'Sí' if rig['pass_deflection'] else 'No'}]),
             hide_index=True,use_container_width=True)
    else:
        st.markdown('### Diámetro mínimo con restricciones simultáneas')
        if opt_strength is None:
            st.info('Sin momento flector y sin torque no puede determinarse '
                    'un diámetro por los criterios implementados.')
        elif opt_combined is not None and not opt_combined['feasible']:
            st.error(opt_combined['message'])
            st.write(f"Diámetro mínimo impuesto por deflexión: "
                     f"{fmt(opt_combined['d_deflection_mm'], 2)} mm.")
        else:
            d1, d2, d3 = st.columns(3)
            d1.metric('Mínimo por resistencia',
                      f"{fmt(opt_strength['min_diameter_mm'], 2)} mm")
            d2.metric('Mínimo por deflexión',
                      f"{fmt(opt_combined['d_deflection_mm'], 2)} mm")
            d3.metric('Mínimo combinado',
                      f"{fmt(opt_combined['min_diameter_mm'], 2)} mm")
            if criteria.max_slope_mrad is not None:
                st.write(f"Mínimo por pendiente: **{fmt(opt_combined['d_slope_mm'], 2)} mm**")
            st.caption('Los diámetros son valores teóricos, no medidas comerciales. '
                       'El mínimo combinado cumple resistencia y los límites de rigidez elegidos, '
                       'pero no garantiza comportamiento dinámico ni un diseño final.')
    
        st.markdown('### Comparación de alternativas de diámetro')
        if opt_strength is None:
            st.info('Ingresa una carga transversal o potencia para comparar diseños.')
        else:
            options = [6, 8, 10, 12, 15, 16, 18, 20, 22, 25, 28, 30, 32, 35,
                       38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 90, 100,
                       110, 120, 140, 160, 180, 200, 220, 240, 250]
            anchor = opt_combined['min_diameter_mm'] if opt_combined['feasible'] else d
            suggested = sorted(sorted(options, key=lambda value: abs(value-anchor))[:8])
            selected = st.multiselect('Diámetros a comparar (mm)', options,
                                      default=suggested,
                                      help='Diámetros de ejemplo; verificar disponibilidad comercial.')
            if selected:
                records = []
                for diameter in sorted(selected):
                    choice = replace(case, diameter_mm=float(diameter))
                    performance = evaluate(choice, data)
                    stiffness = rigidity_analysis(choice, criteria, data)
                    overall = performance['passes_both'] and stiffness['passes_rigidity']
                    records.append({
                        'Diámetro (mm)': diameter,
                        'n estático': performance['n_static'],
                        'n fatiga': performance['n_fatigue'],
                        'Deflexión máx. (mm)': stiffness['max_deflection_mm'],
                        'Pendiente máx. (mrad)': 1000 * stiffness['max_slope_rad'],
                        'Masa estimada (kg)': performance['mass_kg'],
                        'Resistencia': 'Sí' if performance['passes_both'] else 'No',
                        'Rigidez': 'Sí' if stiffness['passes_rigidity'] else 'No',
                        'Cumple todo': 'Sí' if overall else 'No',
                    })
                alternatives = pd.DataFrame(records)
                st.dataframe(alternatives, hide_index=True, use_container_width=True,
                             column_config={
                                 'n estático': st.column_config.NumberColumn(format='%.2f'),
                                 'n fatiga': st.column_config.NumberColumn(format='%.2f'),
                                 'Deflexión máx. (mm)': st.column_config.NumberColumn(format='%.3f'),
                                 'Pendiente máx. (mrad)': st.column_config.NumberColumn(format='%.3f'),
                                 'Masa estimada (kg)': st.column_config.NumberColumn(format='%.3f'),
                             })
                plot_base = alternatives.set_index('Diámetro (mm)')
                st.markdown('#### Factores de seguridad frente al diámetro')
                factors_plot = plot_base[['n estático', 'n fatiga']].copy()
                factors_plot['n estático requerido'] = target_ns
                factors_plot['n fatiga requerido'] = target_nf
                st.line_chart(factors_plot)
                st.markdown('#### Deflexión máxima frente al diámetro')
                delta_plot = plot_base[['Deflexión máx. (mm)']].copy()
                delta_plot['Límite admisible (mm)'] = delta_limit
                st.line_chart(delta_plot)
                st.caption(f'Límite de deflexión definido: {fmt(delta_limit, 3)} mm.')
                st.download_button('Descargar comparación (CSV)',
                                   alternatives.to_csv(index=False).encode('utf-8-sig'),
                                   file_name='MECHDESIGN_v03_comparacion.csv',
                                   mime='text/csv')
                st.caption('Masa de barra maciza ideal con densidad asumida de 7850 kg/m³. '
                           'La lista de diámetros no garantiza disponibilidad comercial '
                           'ni considera pandeo, vibraciones o costo.')
            else:
                st.info('Selecciona al menos un diámetro.')
with tab_pdf:
    if profile is not None:
        st.markdown('### Informe técnico de eje escalonado (NOMINAL)')
        st.write('Informe con tramos, concentraciones ingresadas, resultados de resistencia '
                 'nominal, deformación y limitaciones explícitas de ranuras/hombros.')
        fig=make_rigidity_plot(case,rig)
        try:
            report=stepped_pdf(case,profile,analysis,rig,criteria,fig)
            st.download_button('📄 Descargar informe preliminar PDF v0.6',report,
                     file_name='MECHDESIGN_v05_eje_escalonado.pdf',mime='application/pdf')
        finally:
            plt.close(fig)
    else:
        st.markdown('### Informe técnico actualizado')
        st.write('El PDF contiene parámetros, cargas, reacciones, factores de seguridad, '
                 'deflexión, pendiente, diámetro combinado, esquemas y diagramas.')
        fig_pdf = make_plot(case, data)
        try:
            pdf = to_pdf(case, analysis, data, opt_strength, fig_pdf,
                         criteria, rig, opt_combined)
            st.download_button('📄 Descargar informe técnico MECHDESIGN v0.6',
                               data=pdf, file_name='MECHDESIGN_informe_tecnico_v05.pdf',
                               mime='application/pdf', type='primary')
        except Exception as exc:
            st.error(f'No pudo generarse el informe: {exc}')
        finally:
            plt.close(fig_pdf)
        st.markdown('### Alcance y advertencias')
        st.write('La rigidez se estima mediante teoría de Euler-Bernoulli con apoyos '
                 'indeflectibles, EI constante, deformaciones pequeñas y cargas estáticas '
                 'transversales. Los límites de servicio son introducidos por el usuario. '
                 'No se evalúan vibración, velocidad crítica, rodamientos, torsión variable, '
                 'efectos dinámicos ni carga axial.')

st.divider()
st.caption('MECHDESIGN v0.6 | Prototipo académico. No certifica la seguridad '
           'de máquinas ni reemplaza el diseño y la validación de ingeniería.')
