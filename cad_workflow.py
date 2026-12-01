"""MECHDESIGN v0.6 Streamlit workflow: CAD -> verified dimensions -> loads -> analysis."""
from __future__ import annotations
from io import BytesIO
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from mechdesign_core import PointForce, ShaftCase, SURFACES, RELIABILITY
from rigidity import RigidityCriteria
from stepped import Section, ShaftProfile, validate_profile
from cad_exchange import inspect_uploaded, cadquery_available, EXTENSIONS, MAX_UPLOAD_BYTES, preview_figure
from cad_recognition import recognize_step_bytes, GeometryDetection
from imported_analysis import ImportedCase, analyze_imported
from imported_reporting import imported_pdf


def _mixpoint(origin,axis,vy,vz,x=0,y=0,z=0):
    return np.asarray(origin,dtype=float)+x*np.asarray(axis)+y*np.asarray(vy)+z*np.asarray(vz)


def _annotated_preview(detection:GeometryDetection, loads, a, b, critical=None):
    fig=preview_figure(detection.vertices,detection.faces,'Eje STEP original · posiciones marcadas')
    if detection.axis_xyz is None:
        return fig
    L=detection.profile.length_mm
    rad=detection.profile.max_diameter_mm/2
    p,u,vy,vz=detection.origin_mm,detection.axis_xyz,detection.y_xyz,detection.z_xyz
    for label,x,col in [('Apoyo A',a,'#29c18c'),('Apoyo B',b,'#29c18c')]:
        point=_mixpoint(p,u,vy,vz,x,0,rad*1.45)
        fig.add_trace(go.Scatter3d(x=[point[0]],y=[point[1]],z=[point[2]],
            mode='markers+text',marker=dict(size=8,color=col,symbol='diamond'),
            text=[f'{label} · x={x:g} mm'],textposition='top center',name=label))
        foot=_mixpoint(p,u,vy,vz,x,0,0)
        fig.add_trace(go.Scatter3d(x=[foot[0],point[0]],y=[foot[1],point[1]],z=[foot[2],point[2]],
           mode='lines',line=dict(color=col,width=4,dash='dot'),showlegend=False))
    for i,f in enumerate(loads,1):
        if abs(f.fy_n)+abs(f.fz_n)<1e-10:continue
        direction=np.array(vy)*f.fy_n+np.array(vz)*f.fz_n
        direction/=np.linalg.norm(direction)
        foot=_mixpoint(p,u,vy,vz,f.x_mm,0,0)
        tail=foot-rad*2.2*direction
        tip=foot+rad*.25*direction
        fig.add_trace(go.Scatter3d(x=[tail[0],tip[0]],y=[tail[1],tip[1]],z=[tail[2],tip[2]],
              mode='lines+markers',marker=dict(size=[1,7],color='#f56f5b'),
              line=dict(color='#f56f5b',width=8),name=f'F{i}: Fy={f.fy_n:g}, Fz={f.fz_n:g} N'))
    if critical is not None:
        critical_p=_mixpoint(p,u,vy,vz,critical,rad*1.3,rad*.7)
        fig.add_trace(go.Scatter3d(x=[critical_p[0]],y=[critical_p[1]],z=[critical_p[2]],
            mode='markers+text',marker=dict(size=9,color='#ffd466'),
            text=[f'Sección nominal crítica · x={critical:.1f} mm'],
            textposition='top center',name='Sección nominal crítica'))
    fig.update_layout(showlegend=True,legend=dict(orientation='h',y=-.08,x=0),height=630)
    return fig


def _sections_dataframe(profile):
    return pd.DataFrame([{'Longitud (mm)':s.length_mm,'Diámetro (mm)':s.diameter_mm,
                          'Kt flexión':s.kt_b,'Kts torsión':s.kt_t} for s in profile.sections])


def _dataframe_to_profile(df):
    if df.empty or df.isna().any().any():raise ValueError('Completa todas las filas de la tabla de tramos.')
    try:
        ss=tuple(Section(float(x['Longitud (mm)']),float(x['Diámetro (mm)']),
                float(x['Kt flexión']),float(x['Kts torsión'])) for _,x in df.iterrows())
    except (KeyError,TypeError) as exc:
        raise ValueError('La tabla de tramos requiere Longitud, Diámetro, Kt y Kts.') from exc
    profile=ShaftProfile(ss)
    validate_profile(profile)
    return profile


def _dataframe_to_forces(df,L):
    if df.isna().any().any():raise ValueError('Hay cargas sin completar en la tabla.')
    out=[]
    for i,row in df.iterrows():
        f=PointForce(float(row['x (mm)']),float(row['Fy (N)']),float(row['Fz (N)']))
        if not (math.isfinite(f.x_mm) and math.isfinite(f.fy_n) and math.isfinite(f.fz_n)):
            raise ValueError('Todas las fuerzas deben ser números finitos.')
        if not 0<=f.x_mm<=L:
            raise ValueError(f'Carga {i+1}: la coordenada está fuera del eje 0–{L:g} mm.')
        out.append(f)
    if len(out)>30:raise ValueError('Máximo 30 fuerzas puntuales.')
    return tuple(out)


def _case_export_json(filename,detection,case,result):
    output={'MECHDESIGN_version':'0.6','archivo_referencia':filename,
            'geometria':detection.simple_info(),
            'perfil_confirmado':[{'longitud_mm':s.length_mm,'diametro_mm':s.diameter_mm,
                                  'kt_flexion':s.kt_b,'kts_torsion':s.kt_t} for s in case.profile.sections],
            'apoyos_mm':{'A':case.support_a_mm,'B':case.support_b_mm},
            'fuerzas':[vars(f) for f in case.shaft.loads],
            'material':{'Sut_MPa':case.shaft.sut_mpa,'Sy_MPa':case.shaft.sy_mpa,
                        'E_GPa':case.criteria.young_gpa,
                        'acabado':case.shaft.surface,'confiabilidad':case.shaft.reliability},
            'servicio':{'potencia_kw':case.shaft.power_kw,'rpm':case.shaft.rpm},
            'resultados_nominales':{
                'momento_max_nmm':result['max_moment_nmm'],
                'torque_nmm':result['torque_nmm'],'n_estatico':result['n_static'],
                'n_fatiga':result['n_fatigue'],
                'deflexion_max_mm':result['max_deflection_mm'],
                'pendiente_max_mrad':result['max_slope_mrad'],
                'cumple_criterios_nominales':result['passes_nominal']},
            'advertencia':'Resultados preliminares. El modelo matemático no certifica las entallas ni el equipo.'}
    return json.dumps(output,ensure_ascii=False,indent=2).encode('utf-8')


def render_cad_workflow():
    import streamlit as st
    st.header('📥 CAD → Parametrización → Análisis')
    st.write('Carga una pieza STEP, revisa los tramos detectados y asigna material, apoyos y fuerzas. '
             'Las cotas se extraen de superficies cilíndricas B-Rep; las cargas y condiciones de frontera son **datos del usuario**.')
    st.caption('Motor STEP opcional: CadQuery/OCP. Se conserva intacto el archivo original.')
    uploaded=st.file_uploader('Archivo de pieza CAD (máximo 20 MB)',type=EXTENSIONS,
        key='md06_upload',help='Reconocimiento de tramos: STEP/STP. STL: vista previa solamente. SLDPRT, SLDASM, SLDW y CAD: conversión requerida.')
    if uploaded is None:
        st.info('Para probar el flujo, utiliza el archivo `Eje_escalonado_con_chavetero.step` incluido en `ejemplos/`.')
        return
    name=uploaded.name
    raw=uploaded.getvalue()
    if not raw or len(raw)>MAX_UPLOAD_BYTES:
        st.error('Archivo vacío o superior a 20 MB.');return
    extension=Path(name).suffix.lower()
    if extension not in ('.step','.stp'):
        try:
            imported=inspect_uploaded(name,raw)
            if imported['status']=='ready':
                st.plotly_chart(preview_figure(imported['vertices'],imported['faces'],name),
                                use_container_width=True,config={'displaylogo':False})
            st.warning(imported['message'])
        except Exception as exc:
            st.error(f'El archivo no se pudo interpretar: {exc}')
        st.info('El análisis automático de tramos está habilitado únicamente para STEP/STP con un sólido reconocible. '
                'En SolidWorks exporta primero tu archivo SLDPRT como STEP.')
        return
    if not cadquery_available():
        st.warning('STEP recibido. Para reconocer geometría e importarla necesitas instalar CadQuery.')
        st.code('python -m pip install -r requirements_cad_opcional.txt',language='powershell')
        st.caption('Si la instalación falla en Python 3.13, utiliza un entorno Python compatible, por ejemplo conda/Python 3.12.')
        return
    digest=hashlib.sha256(raw).hexdigest()[:14]
    @st.cache_data(show_spinner=False,max_entries=4)
    def recognition_cached(fname,payload):
        return recognize_step_bytes(fname,payload)
    try:
        with st.spinner('Leyendo el sólido STEP y reconociendo sus superficies cilíndricas...'):
            detection=recognition_cached(name,raw)
    except Exception as exc:
        st.error(f'No pudo reconocerse el STEP: {exc}')
        return
    st.markdown('### 1. Comprobación geométrica')
    if detection.status=='compatible':st.success('Se detectó un perfil coaxial de eje macizo compatible con el análisis preliminar.')
    elif detection.status=='caution':st.warning('Perfil preliminar detectado; existen diferencias geométricas que requieren revisión.')
    else:st.error('No se pudo reconocer un eje macizo escalonado adecuado para el análisis nominal.')
    if detection.profile is None or detection.status=='unsupported':
        st.plotly_chart(preview_figure(detection.vertices,detection.faces,name),
                        use_container_width=True,config={'displaylogo':False})
        for note in detection.warnings:st.warning(note)
        st.info('No se habilita el cálculo sobre geometría no identificada. Admite únicamente pieza sólida coaxial de hasta 12 tramos.')
        return
    profile0=detection.profile
    col1,col2,col3=st.columns(3)
    col1.metric('Longitud detectada',f'{profile0.length_mm:.2f} mm')
    col2.metric('Tramos detectados',str(len(profile0.sections)))
    col3.metric('Diferencia volumétrica',f'{100*detection.volume_difference_fraction:.2f} %')
    for warning in detection.warnings:st.warning(warning)
    st.caption('El sistema propone longitudes y diámetros. **No** detecta automáticamente propiedades del material, '
               'chaveteros completos, radios de acuerdo ni valores Kt/Kts confiables.')
    # This editor has a key tied to file content; choosing a new file resets its defaults.
    editor_key=f'md06_sections_{digest}'
    table=st.data_editor(_sections_dataframe(profile0),key=editor_key,
        hide_index=True,num_rows='dynamic',use_container_width=True,
        column_config={'Longitud (mm)':st.column_config.NumberColumn(format='%.2f'),
                       'Diámetro (mm)':st.column_config.NumberColumn(format='%.2f'),
                       'Kt flexión':st.column_config.NumberColumn(format='%.2f'),
                       'Kts torsión':st.column_config.NumberColumn(format='%.2f')})
    try:
        profile=_dataframe_to_profile(table)
        L=profile.length_mm
        if abs(L-profile0.length_mm)>max(.05,profile0.length_mm*.0001):
            raise ValueError('La longitud confirmada difiere de la longitud axial STEP. '
                             'Corrige los tramos sin alterar la longitud total.')
        if any(abs(s.diameter_mm-v.diameter_mm)>.2 for s,v in zip(profile.sections,profile0.sections)) or len(profile.sections)!=len(profile0.sections):
            st.warning('Has modificado el perfil propuesto: los cálculos emplearán la tabla confirmada, '
                       'NO una modificación del sólido CAD original.')
    except ValueError as exc:
        st.error(f'Corrige el perfil: {exc}')
        st.stop()
    st.markdown('### 2. Apoyos y cargas')
    st.caption('Los controles de posición marcan las ubicaciones en el visor 3D. La interacción se realiza '
               'con campos numéricos (no mediante clic directo sobre la malla). '
               'Dos apoyos simples A y B; pueden dejar voladizos.')
    sb1,sb2=st.columns(2)
    a=sb1.number_input('Apoyo A: x (mm)',min_value=0.,max_value=L,
            value=0.,step=5.,key=f'md06_supp_a_{digest}')
    b=sb2.number_input('Apoyo B: x (mm)',min_value=0.,max_value=L,
            value=float(L),step=5.,key=f'md06_supp_b_{digest}')
    loads_df=st.data_editor(pd.DataFrame([{'x (mm)':round(L/2,3),
                   'Fy (N)':-1000.,'Fz (N)':0.}]),key=f'md06_loads_{digest}',
                   hide_index=True,num_rows='dynamic',use_container_width=True)
    try:
        forces=_dataframe_to_forces(loads_df,L)
    except ValueError as exc:
        st.error(str(exc));return
    st.markdown('### 3. Material y condiciones de servicio')
    cm1,cm2,cm3=st.columns(3)
    sut=cm1.number_input('Sut (MPa)',min_value=1.,value=625.,step=10.)
    sy=cm2.number_input('Sy (MPa)',min_value=1.,value=530.,step=10.)
    young=cm3.number_input('E (GPa)',min_value=1.,value=200.,step=5.)
    cm4,cm5=st.columns(2)
    power=cm4.number_input('Potencia (kW)',min_value=0.,value=3.,step=.25)
    rpm=cm5.number_input('Velocidad (rpm)',min_value=1.,value=1500.,step=50.)
    cm6,cm7=st.columns(2)
    finish=cm6.selectbox('Acabado superficial',list(SURFACES),index=1)
    rel=cm7.selectbox('Confiabilidad',list(RELIABILITY),index=3)
    cm8,cm9,cm10=st.columns(3)
    ns=cm8.number_input('n mínimo estático',min_value=.1,value=1.50,step=.1)
    nf=cm9.number_input('n mínimo fatiga',min_value=.1,value=1.80,step=.1)
    maximum_def=cm10.number_input('Deflexión admisible (mm)',min_value=.001,value=.50,step=.1,format='%.3f')
    with st.expander('Criterio opcional de pendiente'):
        check_slope=st.checkbox('Aplicar pendiente máxima',value=False)
        slope=st.number_input('Pendiente admisible (mrad)',min_value=.01,value=2.,step=.25,
                    disabled=not check_slope)
    st.markdown('### 4. Vista CAD con posiciones de servicio')
    st.caption('La malla en gris es el sólido STEP **sin alterar**. Marcadores verdes: apoyos; '
               'marcadores rojos: fuerzas definidas en el marco local Y/Z.')
    st.plotly_chart(_annotated_preview(detection,forces,a,b),use_container_width=True,
                    config={'displaylogo':False,'scrollZoom':True})
    confirm1=st.checkbox('Confirmo que el archivo está en milímetros y representa un eje macizo adecuado para el modelo.',
                         key=f'md06_confirmation_mm_{digest}')
    confirm2=st.checkbox('He revisado los tramos, las cargas, las posiciones de los apoyos y las propiedades del material.',
                         key=f'md06_confirmation_data_{digest}')
    if not(confirm1 and confirm2):
        st.info('Confirma ambas condiciones para habilitar el análisis matemático.')
        return
    try:
        shaft=ShaftCase(length_mm=L,diameter_mm=profile.min_diameter_mm,loads=forces,
           power_kw=power,rpm=rpm,sut_mpa=sut,sy_mpa=sy,
           surface=finish,reliability=rel,target_n_fatigue=nf,target_n_static=ns)
        criteria=RigidityCriteria(young_gpa=young,max_deflection_mm=maximum_def,
                                 max_slope_mrad=slope if check_slope else None)
        case=ImportedCase(shaft=shaft,profile=profile,support_a_mm=a,support_b_mm=b,criteria=criteria)
        result=analyze_imported(case)
    except (ValueError,TypeError,OverflowError,ZeroDivisionError) as exc:
        st.error(f'No se puede calcular el caso: {exc}');return
    st.markdown('### 5. Resultados del eje importado')
    k1,k2,k3,k4,k5=st.columns(5)
    k1.metric('M máximo',f"{result['max_moment_nmm']/1000:.2f} N·m")
    k2.metric('n estático',f"{result['n_static']:.2f}")
    k3.metric('n fatiga',f"{result['n_fatigue']:.2f}")
    k4.metric('Deflexión',f"{result['max_deflection_mm']:.4f} mm")
    k5.metric('Pendiente',f"{result['max_slope_mrad']:.3f} mrad")
    if result['passes_nominal']:
        st.success('El perfil CONFIRMADO cumple los criterios NOMINALES ingresados. '
                   'Esto no valida entallas ni toda la máquina.')
    else:
        st.error('El perfil NO cumple uno o más criterios NOMINALES del usuario.')
    st.warning('La evaluación es NOMINAL. Los chaveteros, los hombros, el alojamiento de rodamientos '
               'y las variaciones locales de sección requieren factores de concentración o análisis específicos; '
               'sin ellos NO puede certificarse el diseño.')
    r=result['reactions']
    st.dataframe(pd.DataFrame([
       {'Apoyo':'A','x (mm)':a,'Ry (N)':r['RAy_N'],'Rz (N)':r['RAz_N']},
       {'Apoyo':'B','x (mm)':b,'Ry (N)':r['RBy_N'],'Rz (N)':r['RBz_N']}]),
       hide_index=True,use_container_width=True)
    tt=st.tabs(['📉 Cortante y momentos','📐 Rigidez','🔍 Secciones críticas','🧊 Vista marcada','📄 Reportes'])
    with tt[0]:
        dx=pd.DataFrame({'x (mm)':result['x_mm'],
          'Vy (N)':result['shear_y_n'],'Vz (N)':result['shear_z_n']}).set_index('x (mm)')
        st.line_chart(dx)
        moments=pd.DataFrame({'x (mm)':result['x_mm'],
                   'Mz (N·m)':result['mz_nmm']/1000,
                   'My (N·m)':result['my_nmm']/1000,
                   'M resultante (N·m)':result['magnitude_moment_nmm']/1000}).set_index('x (mm)')
        st.line_chart(moments)
    with tt[1]:
        frame=pd.DataFrame({'x (mm)':result['x_mm'],'vy (mm)':result['vy_mm'],
                            'vz (mm)':result['vz_mm'],
                            'v resultante (mm)':result['deflection_mm']}).set_index('x (mm)')
        st.line_chart(frame)
        st.caption('Deflexión Euler-Bernoulli y dos apoyos de desplazamiento nulo. '
                   'Se admiten voladizos; las inclinaciones de los rodamientos no están restringidas.')
    with tt[2]:
        st.dataframe(pd.DataFrame(result['rows'])[['tramo','x_mm','d_mm','momento_nmm',
                 'n_estatico','n_fatiga','Kt','Kts']],hide_index=True,use_container_width=True)
        st.info('Sección nominal más exigida: tramo '
                +str(result['critical_row']['tramo'])+' · x = '
                +f"{result['critical_row']['x_mm']:.2f} mm.")
    with tt[3]:
        st.plotly_chart(_annotated_preview(detection,forces,a,b,result['critical_row']['x_mm']),
                        use_container_width=True,config={'displaylogo':False})
    with tt[4]:
        det=detection.simple_info()
        try:
            pdf=imported_pdf(name,det,case,result)
            st.download_button('📄 Descargar informe preliminar PDF',data=pdf,
                 file_name='MECHDESIGN_analisis_CAD_v06.pdf',mime='application/pdf')
        except Exception as exc:
            st.warning(f'No se pudo crear PDF: {exc}')
        st.download_button('⬇️ Exportar configuración y resultados (JSON)',
              data=_case_export_json(name,detection,case,result),
              file_name='MECHDESIGN_parametros_CAD_v06.json',mime='application/json')
        st.download_button('⬇️ Exportar secciones evaluadas (CSV)',
              data=pd.DataFrame(result['rows']).to_csv(index=False).encode('utf-8-sig'),
              file_name='MECHDESIGN_secciones_CAD_v06.csv',mime='text/csv')
        st.caption('El informe registra explícitamente las hipótesis, las dimensiones confirmadas '
                   'y las propiedades manuales. El STEP original permanece sin modificar.')
