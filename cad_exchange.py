"""Optional CAD B-Rep backend and upload inspection for MECHDESIGN.

STEP import/export and real keyway booleans require CadQuery/OCP. The basic
3D viewer and stepped STL do not need CadQuery. Imported CAD files are never
fed silently to the analytical solver; user must enter/verify shaft sections.
"""
from __future__ import annotations
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import numpy as np
import plotly.graph_objects as go

from stepped import ShaftProfile, validate_profile

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
EXTENSIONS = ['step','stp','stl','sldprt','sldasm','sldw','cad']

def cadquery_available() -> bool:
    try:
        import cadquery
        return True
    except (ImportError, OSError):
        return False


def build_brep(profile: ShaftProfile):
    """Return a real CadQuery solid with square-shoulder steps and rectangular keyways.

    Keyways have SQUARE ends, zero edge fillet, simplified geometries.
    """
    validate_profile(profile)
    try:
        import cadquery as cq
    except (ImportError,OSError) as exc:
        raise RuntimeError('CadQuery no está disponible; instala el motor CAD opcional.') from exc
    solids=[]
    for x0,x1,s,_ in profile.spans():
        solids.append(cq.Solid.makeCylinder(s.diameter_mm/2,s.length_mm,
                                           cq.Vector(x0,0,0),cq.Vector(1,0,0)))
    solid=solids[0]
    for item in solids[1:]:
        solid=solid.fuse(item)
    for k in profile.keyways:
        start,_,s,_=profile.spans()[k.section-1]
        radius=s.diameter_mm/2
        # Slot is cut radially from positive Z into the corresponding segment.
        # Positioned on positive Z and rotated about shaft X by angle_deg.
        cutter=cq.Solid.makeBox(k.length_mm,k.width_mm,radius,
                 cq.Vector(start+k.offset_mm,-k.width_mm/2,radius-k.depth_mm))
        if abs(k.angle_deg) > 1e-10:
            cutter=cutter.rotate((0,0,0),(1,0,0),k.angle_deg)
        solid=solid.cut(cutter)
    if solid.isNull() or not solid.isValid() or solid.Volume()<=0:
        raise ValueError('No se pudo generar una geometría sólida válida.')
    return solid


def brep_to_mesh(shape, linear_tol: float = .40, angular_tol: float = .20):
    """Tessellate CadQuery shape, all positions in millimetres."""
    vertices, faces = shape.tessellate(linear_tol,angular_tol)
    vs=np.array([[float(v.x),float(v.y),float(v.z)] for v in vertices],dtype=float)
    fs=np.asarray(faces,dtype=np.int32)
    if not len(fs) or not len(vs) or fs.max()>=len(vs):
        raise ValueError('El modelo no produjo una malla válida.')
    if len(fs)>250_000:
        raise ValueError('Archivo demasiado complejo para el visor (más de 250.000 caras).')
    return vs,fs


def export_step(profile:ShaftProfile) -> bytes:
    """Export a watertight B-Rep STEP model, with true slot cuts if configured."""
    import cadquery as cq
    solid=build_brep(profile)
    with TemporaryDirectory() as folder:
        target=Path(folder)/'MECHDESIGN_eje_escalonado.step'
        cq.exporters.export(solid,str(target),exportType='STEP')
        return target.read_bytes()


def export_stl_exact(profile:ShaftProfile) -> bytes:
    """Tessellate actual B-Rep; includes keyway slots (unlike fallback mesh)."""
    shape=build_brep(profile)
    with TemporaryDirectory() as folder:
        target=Path(folder)/'MECHDESIGN_eje_escalonado.stl'
        shape.exportStl(str(target),tolerance=.15,angularTolerance=.12)
        return target.read_bytes()


def inspect_uploaded(name:str, file_bytes:bytes) -> dict:
    """Inspect an uploaded file, never claiming proprietary data was parsed."""
    if len(file_bytes)>MAX_UPLOAD_BYTES:
        raise ValueError('El archivo excede 20 MB. Reduce el tamaño o exporta solo la pieza.')
    if not file_bytes:
        raise ValueError('El archivo está vacío.')
    suffix=Path(name).suffix.lower()
    if suffix in ('.sldprt','.sldasm','.sldw','.cad'):
        return {'status':'conversion_needed', 'extension':suffix,
                'message':('Archivo recibido, pero no interpretado. Convierte desde tu software CAD '
                           'a STEP (.step/.stp), preferentemente AP214/AP242; si solo quieres '
                           'visualizar, STL también funciona. No se ha analizado la geometría.')}
    if suffix in ('.step','.stp'):
        if not cadquery_available():
            return {'status':'backend_missing','extension':suffix,
                    'message':'STEP reconocido; la conversión 3D requiere CadQuery/OCP opcional. '
                              'El cálculo de ejes sigue funcionando sin instalarlo.'}
        import cadquery as cq
        with TemporaryDirectory() as folder:
            filename=Path(folder)/('upload'+suffix)
            filename.write_bytes(file_bytes)
            try:
                imported=cq.importers.importStep(str(filename))
                vals=imported.vals()
                if not vals:
                    raise ValueError('El archivo STEP no contiene geometría utilizable.')
                solid=cq.Compound.makeCompound(vals)
                verts,faces=brep_to_mesh(solid)
                bb=solid.BoundingBox()
                return {'status':'ready','extension':suffix,
                        'vertices':verts,'faces':faces,
                        'extent_mm':(bb.xlen,bb.ylen,bb.zlen),
                        'volume_mm3':float(solid.Volume()),
                        'message':'STEP cargado y triangulado. Vista previa sin vincular al cálculo mecánico.'}
            except Exception as exc:
                raise ValueError('El motor CAD no pudo interpretar el archivo STEP: '+str(exc)[:220]) from exc
    if suffix=='.stl':
        try:
            import trimesh
            mesh=trimesh.load(BytesIO(file_bytes),file_type='stl',force='mesh',process=True)
            verts=np.asarray(mesh.vertices,dtype=float)
            faces=np.asarray(mesh.faces,dtype=np.int32)
            if not len(verts) or not len(faces) or len(faces)>250_000:
                raise ValueError('Malla STL vacía o mayor de 250.000 caras.')
            bb=np.ptp(verts,axis=0)
            return {'status':'ready','extension':suffix,
                    'vertices':verts,'faces':faces,
                    'extent_mm':tuple(float(x) for x in bb),
                    'volume_mm3':abs(float(mesh.volume)) if mesh.is_watertight else None,
                    'message':'STL cargado como malla. Sus unidades son desconocidas: se asumen mm únicamente para mostrar cotas.'}
        except Exception as exc:
            raise ValueError('No se pudo leer el STL: '+str(exc)[:220]) from exc
    raise ValueError('Extensión no admitida.')


def preview_figure(vertices,faces,title='Modelo CAD importado'):
    if len(vertices)==0 or len(faces)==0:
        raise ValueError('No hay malla para mostrar.')
    fig=go.Figure(go.Mesh3d(x=vertices[:,0],y=vertices[:,1],z=vertices[:,2],
                            i=faces[:,0],j=faces[:,1],k=faces[:,2],
                            color='#9facbd',flatshading=True,
                            lighting=dict(ambient=.58,diffuse=.75,specular=.30),
                            name='Geometría importada'))
    fig.update_layout(height=540,paper_bgcolor='#111820',
                      title=title,showlegend=False,font=dict(color='#dfecfa'),
                      margin=dict(l=0,r=0,b=0,t=45),
                      scene=dict(aspectmode='data',
                                 xaxis=dict(title='X'),yaxis=dict(title='Y'),
                                 zaxis=dict(title='Z'),bgcolor='#111820'))
    return fig
