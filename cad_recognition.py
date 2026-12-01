"""Conservative STEP recognition of coaxial, cylindrical, solid shafts.

This is geometric *inference*, not a universal CAD feature recognizer.
Only one valid B-Rep solid with sufficiently similar volume to a union of
coaxial solid cylinders is eligible for a confirmed nominal beam analysis.
The import user MUST validate geometry, units, and support/load conditions.

Coordinate convention: x = positive axial distance from origin_mm; Y and Z
are the two orthonormal directions in the returned world-space frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import numpy as np

from stepped import Section, ShaftProfile, validate_profile
from cad_exchange import MAX_UPLOAD_BYTES, brep_to_mesh


@dataclass(frozen=True)
class GeometryDetection:
    profile: ShaftProfile | None
    origin_mm: tuple[float, float, float] | None
    axis_xyz: tuple[float, float, float] | None
    y_xyz: tuple[float, float, float] | None
    z_xyz: tuple[float, float, float] | None
    volume_mm3: float | None
    ideal_volume_mm3: float | None
    volume_difference_fraction: float | None
    bounding_size_mm: tuple[float, float, float] | None
    warnings: tuple[str, ...]
    status: str  # compatible | caution | unsupported
    vertices: np.ndarray | None
    faces: np.ndarray | None
    source: str = 'step'

    def simple_info(self) -> dict:
        return {
            'estado':self.status,
            'longitud_mm':None if not self.profile else self.profile.length_mm,
            'tramos':[] if not self.profile else [
                {'n':i, 'longitud_mm':s.length_mm,'diametro_mm':s.diameter_mm}
                for i,s in enumerate(self.profile.sections, 1)],
            'diferencia_volumen_pct':None if self.volume_difference_fraction is None else 100*self.volume_difference_fraction,
            'advertencias':list(self.warnings),
            'origen_mm':self.origin_mm, 'eje':self.axis_xyz,
            'direccion_y':self.y_xyz, 'direccion_z':self.z_xyz,
        }


def _unit(vec):
    vec=np.asarray(vec,dtype=float)
    length=float(np.linalg.norm(vec))
    if length<1e-12: raise ValueError('Dirección de eje nula.')
    return vec/length


def _local_axes(u):
    """Local +Y and +Z. For a global +X shaft: +Y=global Y, +Z=global Z."""
    ref=np.array([0.,1.,0.]) if abs(u[1])<.9 else np.array([0.,0.,1.])
    vy=_unit(ref-np.dot(ref,u)*u)
    vz=_unit(np.cross(u,vy))
    return vy,vz


def _sort_merge_intervals(intervals, tol=.05):
    intervals=sorted((float(a),float(b)) for a,b in intervals if b>a)
    merged=[]
    for a,b in intervals:
        if merged and a<=merged[-1][1]+tol:
            merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else: merged.append((a,b))
    return merged


def _detect_cylinders(shape) -> GeometryDetection:
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    warnings=[]
    solids=shape.Solids()
    if len(solids)!=1 or not solids[0].isValid():
        return GeometryDetection(None,None,None,None,None,None,None,None,None,
                     ('Se requiere una única pieza sólida B-Rep válida, sin ensamblajes ni cuerpos múltiples.',),
                     'unsupported',None,None)
    solid=solids[0]
    bb=solid.BoundingBox()
    box=(float(bb.xlen),float(bb.ylen),float(bb.zlen))
    vol=float(solid.Volume())
    if vol<=0:
        raise ValueError('El STEP carece de volumen sólido positivo.')
    cyl=[]
    for f in solid.Faces():
        if f.geomType()!='CYLINDER':continue
        c=BRepAdaptor_Surface(f.wrapped,True).Cylinder()
        a=c.Axis()
        p=np.array((a.Location().X(),a.Location().Y(),a.Location().Z()))
        u=_unit((a.Direction().X(),a.Direction().Y(),a.Direction().Z()))
        # The faces are bounded cylinders; the non-cylindrical faces may
        # be shoulders or keyway cuts and are NOT used to extract diameters.
        cylindrical_vertices=np.array([v.toTuple() for v in f.Vertices()],dtype=float)
        if len(cylindrical_vertices)<1:
            continue
        cyl.append({'radius':float(c.Radius()),'p':p,'u':u,
                    'area':float(f.Area()),'vertices':cylindrical_vertices})
    if not cyl:
        return GeometryDetection(None,None,None,None,None,vol,None,None,box,
                 ('No se encontraron caras cilíndricas STEP para determinar el eje.',),
                 'unsupported',None,None)
    # Pick the cylinder axis with the largest total coaxial lateral area,
    # not merely the first cylinder face. It helps reject off-axis holes.
    candidates=[]
    for item in cyl:
        u=item['u'];p=item['p']
        group=[]
        for other in cyl:
            if abs(float(np.dot(u,other['u'])))<.9999:continue
            radial=np.linalg.norm(np.cross(other['p']-p,u))
            if radial<max(.03,.001*item['radius']):group.append(other)
        candidates.append((sum(c['area'] for c in group),item,group))
    _,anchor,group=max(candidates,key=lambda v:v[0])
    u=np.array(anchor['u'])
    # Deterministic axial direction: largest world component points positive.
    if u[int(np.argmax(np.abs(u)))]<0:u=-u
    p=np.array(anchor['p'])
    shaft_vertices=np.array([v.toTuple() for v in solid.Vertices()],dtype=float)
    if not len(shaft_vertices):
        return GeometryDetection(None,None,None,None,None,vol,None,None,box,
                 ('No se encontraron vértices para determinar los extremos axiales.',),
                 'unsupported',None,None)
    proj=np.dot(shaft_vertices-p,u)
    minimum,maximum=float(proj.min()),float(proj.max())
    L=maximum-minimum
    if L<=0:
        return GeometryDetection(None,None,None,None,None,vol,None,None,box,
              ('El sólido no presenta una longitud axial positiva.',),'unsupported',None,None)
    radial_at_vertex=shaft_vertices-(p+np.outer(proj,u))
    # Radial max only used to flag sections protruding beyond coaxial cylinders.
    max_rad=float(np.max(np.linalg.norm(radial_at_vertex,axis=1)))
    intervals=[]
    for c in group:
        t=np.dot(c['vertices']-p,u)-minimum
        lo,hi=float(t.min()),float(t.max())
        if hi-lo>1e-4:
            intervals.append((lo,hi,c['radius']))
    if not intervals:
        return GeometryDetection(None,None,None,None,None,vol,None,None,box,
                 ('No hay superficies cilíndricas longitudinales útiles.',),
                 'unsupported',None,None)
    boundary=[0.,L]
    for a,b,_ in intervals:boundary.extend([max(0.,a),min(L,b)])
    boundary.sort()
    # 0.05 mm resolution for adjacent face seams/tolerances.
    cuts=[boundary[0]]
    for v in boundary[1:]:
        if v-cuts[-1]>.05:cuts.append(v)
    if L-cuts[-1]>.05:cuts.append(L)
    else:cuts[-1]=L
    raw=[]; gaps=0.
    for a,b in zip(cuts[:-1],cuts[1:]):
        midpoint=(a+b)/2
        covering=[r for p0,p1,r in intervals if p0-.06<=midpoint<=p1+.06]
        if not covering:
            gaps+=b-a
            continue
        # Coaxial internal bores have lower radius. Diameter is based on
        # outermost cylindrical surface and volume check detects voids.
        radius=max(covering)
        raw.append((a,b,2*radius))
    if not raw:
        return GeometryDetection(None,None,None,None,None,vol,None,None,box,
             ('No se pudo reconstruir un perfil de cilindros coaxiales.',),'unsupported',None,None)
    # Merge adjacent axial intervals of equal diameter.
    sections=[]
    for start,end,diam in raw:
        if sections and abs(start-sections[-1][1])<.07 and abs(diam-sections[-1][2])<.07:
            old=sections[-1]; sections[-1]=(old[0],end,old[2])
        else: sections.append((start,end,diam))
    uncovered=L-sum(b-a for a,b,d in sections)
    coverage=1.0-uncovered/L
    if coverage<.98 or gaps/L>.02:
        warnings.append('Hay regiones axiales sin superficie cilíndrica reconocible; puede haber filetes, conos u otras geometrías.')
    if len(sections)>12:
        warnings.append('Más de 12 tramos reconocidos; el núcleo actual admite hasta 12.')
    if any(a<-.1 or b>L+.1 for a,b,d in sections):
        warnings.append('Los intervalos geométricos detectados exceden la longitud axial esperada.')
    if sections[0][0]>.1 or sections[-1][1]<L-.1:
        warnings.append('Las caras cilíndricas no cubren los extremos del sólido.')
    if len(sections)<1 or len(sections)>12 or coverage<.98 or sections[0][0]>.1 or sections[-1][1]<L-.1:
        profile=None
    else:
        segments=tuple(Section(length_mm=float(b-a),diameter_mm=float(d)) for a,b,d in sections)
        profile=ShaftProfile(segments)
        try:
            validate_profile(profile)
        except ValueError as exc:
            warnings.append(f'Perfil fuera del rango admisible: {exc}')
            profile=None
    ideal_volume=profile.volume_mm3 if profile else None
    difference=abs(vol-ideal_volume)/ideal_volume if ideal_volume else None
    if difference is not None and difference>.002:
        warnings.append(f'Volumen CAD y modelo cilíndrico nominal difieren {difference*100:.2f} %. Puede haber chaveteros, agujeros o rasgos no modelados.')
    if profile and max_rad>profile.max_diameter_mm/2+.5:
        warnings.append('Hay geometría por fuera del radio cilíndrico reconocido.')
    if any('No hay' in note for note in warnings):profile=None
    if profile is None:status='unsupported'
    elif difference is not None and difference>.08:status='unsupported'
    elif difference is not None and (difference>.002 or warnings):status='caution'
    else:status='compatible'
    if status=='unsupported':
        warnings.append('El archivo NO se vincula al cálculo como eje macizo escalonado reconocido. Verifica su geometría en CAD.')
    elif status=='caution':
        warnings.append('Perfil nominal propuesto: confirma dimensiones y que los detalles no modelados no invalidan el modelo de viga.')
    origin=p+u*minimum
    vy,vz=_local_axes(u)
    return GeometryDetection(profile,tuple(float(v) for v in origin),tuple(float(v) for v in u),
                              tuple(float(v) for v in vy),tuple(float(v) for v in vz),
                              vol,ideal_volume,difference,box,tuple(warnings),status,None,None)


def recognize_step_bytes(filename: str, payload:bytes, max_faces:int=250_000) -> GeometryDetection:
    """Read a STEP as a single B-Rep solid, infer coaxial diameters, return mesh.

    The detector will not silently treat a hollow/complex shape as a solid shaft.
    The preview works even for unrecognized single-solid shapes.
    """
    import cadquery as cq
    if len(payload)>MAX_UPLOAD_BYTES or not payload:
        raise ValueError('Archivo vacío o superior al límite de 20 MB.')
    if Path(filename).suffix.lower() not in ('.step','.stp'):
        raise ValueError('El reconocimiento paramétrico solo admite .step/.stp.')
    with TemporaryDirectory() as folder:
        path=Path(folder)/('upload'+Path(filename).suffix.lower())
        path.write_bytes(payload)
        try:
            ws=cq.importers.importStep(str(path));vals=ws.vals()
            if not vals:raise ValueError('El STEP está vacío.')
            solid=cq.Compound.makeCompound(vals)
            detection=_detect_cylinders(solid)
            vertices,faces=brep_to_mesh(solid)
            if len(faces)>max_faces:raise ValueError('Malla mayor a 250.000 caras.')
            return GeometryDetection(**{**detection.__dict__, 'vertices':vertices,'faces':faces})
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError('No fue posible interpretar el STEP con CadQuery: '+str(exc)[:200]) from exc
