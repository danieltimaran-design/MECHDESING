"""Interactive triangulated CAD-style preview and binary STL export.

The geometry is a *uniform, circular, solid shaft* whose X axis runs
from x=0 (bearing A) to x=L (bearing B). All vertices use millimetres.
This is an STL surface mesh, not a parametric STEP/BREP solid.
The analytical strength/rigidity modules do not analyse shaft steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
import struct

import numpy as np
import plotly.graph_objects as go


@dataclass(frozen=True)
class ShaftGeometry:
    length_mm: float
    diameter_mm: float
    facets: int = 96

    def __post_init__(self) -> None:
        if (not math.isfinite(self.length_mm) or not math.isfinite(self.diameter_mm)
                or self.length_mm <= 0 or self.diameter_mm <= 0):
            raise ValueError('Longitud y diámetro deben ser positivos y finitos.')
        if not isinstance(self.facets, int) or not 12 <= self.facets <= 256:
            raise ValueError('Facetas de circunferencia: 12 a 256.')

    @property
    def volume_mm3(self) -> float:
        return math.pi * self.diameter_mm**2 * self.length_mm / 4


def shaft_mesh(geom: ShaftGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Return (N,3) vertices, (M,3) oriented triangles for closed cylinder.

    Triangles: walls (2*n), cap at A (n), cap at B (n). All faces face outward.
    """
    n = geom.facets
    theta = 2 * math.pi * np.arange(n) / n
    radius = geom.diameter_mm/2
    yz = np.column_stack([radius*np.cos(theta),radius*np.sin(theta)])
    ring_a = np.column_stack([np.zeros(n),yz])
    ring_b = np.column_stack([np.full(n,geom.length_mm),yz])
    centers = np.array([[0.,0.,0.],[geom.length_mm,0.,0.]])
    verts = np.vstack((ring_a,ring_b,centers))
    faces: list[tuple[int,int,int]]=[]
    ca,cb=2*n,2*n+1
    for j in range(n):
        k=(j+1)%n
        # Wall triangles have outward normals (+y at theta=0).
        faces.extend([(j,k,n+j),(k,n+k,n+j)])
        # At A cap normal is -x, and at B cap normal is +x.
        faces.extend([(ca,k,j),(cb,n+j,n+k)])
    return verts, np.asarray(faces,dtype=np.int32)


def binary_stl(geom:ShaftGeometry, name:str='MECHDESIGN_EJE') -> bytes:
    """Binary STL in model millimetres. STL itself does not encode units."""
    verts,faces=shaft_mesh(geom)
    header=(f'{name} - unidades mm; STL mesh no parametrico').encode('ascii','replace')[:80]
    output=BytesIO()
    output.write(header.ljust(80,b' '))
    output.write(struct.pack('<I',len(faces)))
    for ia,ib,ic in faces:
        a,b,c=verts[ia],verts[ib],verts[ic]
        normal=np.cross(b-a,c-a)
        length=float(np.linalg.norm(normal))
        if length==0:
            raise ValueError('Malla degenerada.')
        normal=normal/length
        output.write(struct.pack('<12fH',*(float(v) for v in (*normal,*a,*b,*c)),0))
    return output.getvalue()


def _circle_line(x:float,radius:float,n:int=100) -> go.Scatter3d:
    t=np.linspace(0,2*math.pi,n)
    return go.Scatter3d(x=np.full(n,x),y=radius*np.cos(t),z=radius*np.sin(t),
                       mode='lines',line=dict(color='#ffb75b',width=5),
                       name='Sección crítica',showlegend=False,hoverinfo='skip')


def make_cad_figure(geom:ShaftGeometry,loads=(),critical_x_mm:float|None=None,
                    show_forces:bool=True,show_supports:bool=True,
                    show_critical:bool=True,cad_view:bool=True) -> go.Figure:
    """Show a CAD-style 3D surface, plus schematic, NOT dimensioned force arrows."""
    verts,faces=shaft_mesh(geom)
    fig=go.Figure()
    fig.add_trace(go.Mesh3d(x=verts[:,0],y=verts[:,1],z=verts[:,2],
                            i=faces[:,0],j=faces[:,1],k=faces[:,2],
                            color='#95a4b5',opacity=1,flatshading=True,
                            lighting=dict(ambient=.50,diffuse=.75,specular=.45,
                                          roughness=.23,fresnel=.15),
                            lightposition=dict(x=600,y=280,z=480),
                            name='Eje macizo',hovertemplate='x=%{x:.1f} mm<br>Y=%{y:.1f} mm<br>Z=%{z:.1f} mm<extra></extra>'))
    r=geom.diameter_mm/2
    if show_supports:
        for x,name in ((0.,'A'),(geom.length_mm,'B')):
            theta=np.linspace(0,2*math.pi,96)
            fig.add_trace(go.Scatter3d(x=np.full(len(theta),x),
                y=1.25*r*np.cos(theta),z=1.25*r*np.sin(theta),
                mode='lines',line=dict(color='#34d5ee',width=6),
                showlegend=False,hoverinfo='skip'))
            fig.add_trace(go.Scatter3d(x=[x],y=[0],z=[-2.1*r],mode='text',
                text=[name],textfont=dict(size=14,color='#32c5e5'),
                showlegend=False,hoverinfo='skip'))
    if show_critical and critical_x_mm is not None and 0<=critical_x_mm<=geom.length_mm:
        fig.add_trace(_circle_line(float(critical_x_mm),1.02*r))
    if show_forces:
        for idx,force in enumerate(loads,1):
            fy=float(force.fy_n)
            fz=float(force.fz_n)
            mag=math.hypot(fy,fz)
            if mag<=0: continue
            dy,dz=fy/mag,fz/mag
            x=float(force.x_mm)
            y0,z0=-dy*(3.4*r),-dz*(3.4*r)
            y1,z1=-dy*(1.06*r),-dz*(1.06*r)
            fig.add_trace(go.Scatter3d(x=[x,x],y=[y0,y1],z=[z0,z1],
                mode='lines',line=dict(color='#fb784c',width=9),
                hovertemplate=f'Carga {idx}: Fy={fy:,.1f} N, Fz={fz:,.1f} N<extra></extra>',
                name=f'Carga {idx}',showlegend=False))
            fig.add_trace(go.Cone(x=[x],y=[y1],z=[z1],u=[0.],v=[dy],w=[dz],
                anchor='tip',sizemode='absolute',sizeref=0.70*r,
                colorscale=[[0,'#fb784c'],[1,'#fb784c']],showscale=False,
                hovertemplate=f'Carga {idx}: Fy={fy:,.1f} N, Fz={fz:,.1f} N<extra></extra>',
                name=f'Carga {idx}',showlegend=False))
    ratio=(4,1,1) if cad_view else (geom.length_mm,geom.diameter_mm,geom.diameter_mm)
    ratio=np.asarray(ratio,dtype=float)
    ratio=ratio/np.max(ratio)*4
    fig.update_layout(
        height=560, margin=dict(l=0,r=0,t=38,b=0),
        paper_bgcolor='#10171f',font=dict(color='#e0e6ed'),
        title=dict(text='Eje circular macizo · geometría nominal',x=.02,font=dict(size=17)),
        scene=dict(xaxis=dict(title='X (mm)',backgroundcolor='#10171f',
                              gridcolor='#334455',zerolinecolor='#536579'),
                   yaxis=dict(title='Y (mm)',backgroundcolor='#10171f',
                              gridcolor='#334455',zerolinecolor='#536579'),
                   zaxis=dict(title='Z (mm)',backgroundcolor='#10171f',
                              gridcolor='#334455',zerolinecolor='#536579'),
                   aspectmode='manual',
                   aspectratio=dict(x=float(ratio[0]),y=float(ratio[1]),z=float(ratio[2])),
                   camera=dict(eye=dict(x=1.50,y=1.65,z=.95),
                               up=dict(x=0,y=0,z=1)),
                   bgcolor='#10171f'),
        showlegend=False, uirevision=f'{geom.length_mm}-{geom.diameter_mm}-{cad_view}')
    return fig


# -----------------------------------------------------------------------
# Stepped shaft mesh with annular shoulder faces, created without CadQuery.
# Keyway physical recesses are NOT included in this fallback mesh. Use
# cad_exchange.build_brep for true boolean cutouts and STEP export.
# -----------------------------------------------------------------------

def stepped_shaft_mesh(profile,facets:int=96):
    """Closed triangulated surface of a solid stepped shaft (NO keyway cuts).

    The 2*n faces at every axial profile transition cover either a cylinder
    side or an annular shoulder. Shared rings make the surface watertight.
    """
    from stepped import validate_profile
    validate_profile(profile)
    if not isinstance(facets,int) or not 12<=facets<=256:
        raise ValueError('Número de facetas fuera de rango 12..256.')
    rings=[]
    x0=0.; last_r=None
    for s in profile.sections:
        r=s.diameter_mm/2
        if last_r is None or abs(last_r-r)>1e-8:
            rings.append((x0,r))
        rings.append((x0+s.length_mm,r))
        x0+=s.length_mm
        last_r=r
    theta=2*np.pi*np.arange(facets)/facets
    vertices=[]
    for x,r in rings:
        vertices.extend((float(x),float(r*np.cos(a)),float(r*np.sin(a))) for a in theta)
    vertices.extend([(0.,0.,0.),(profile.length_mm,0.,0.)])
    faces=[]
    for p in range(len(rings)-1):
        start=p*facets;end=(p+1)*facets
        for j in range(facets):
            k=(j+1)%facets
            faces.extend([(start+j,start+k,end+j),
                          (start+k,end+k,end+j)])
    cap_a=len(rings)*facets
    cap_b=cap_a+1
    last=(len(rings)-1)*facets
    for j in range(facets):
        k=(j+1)%facets
        faces.extend([(cap_a,k,j),(cap_b,last+j,last+k)])
    return np.asarray(vertices,dtype=float),np.asarray(faces,dtype=np.int32)


def stl_from_mesh(vertices:np.ndarray,faces:np.ndarray,name='MECHDESIGN_ESCALONADO') -> bytes:
    header=(name+'; unidades nominales: mm').encode('ascii','replace')[:80]
    out=BytesIO()
    out.write(header.ljust(80,b' '))
    out.write(struct.pack('<I',len(faces)))
    for ia,ib,ic in faces:
        a,b,c=vertices[ia],vertices[ib],vertices[ic]
        norm=np.cross(b-a,c-a)
        norm_len=np.linalg.norm(norm)
        if norm_len<1e-12: raise ValueError('Malla degenerada (cara de área cero).')
        norm=norm/norm_len
        out.write(struct.pack('<12fH',*(float(v) for v in (*norm,*a,*b,*c)),0))
    return out.getvalue()


def stepped_cad_figure(profile, facets=96,loads=(),critical_x_mm=None,
                        cad_view=True,mesh_override=None,show_supports=True):
    """Display stepped shaft, supports, force arrows, shoulders and a critical ring."""
    from stepped import validate_profile
    validate_profile(profile)
    v,t=mesh_override if mesh_override is not None else stepped_shaft_mesh(profile,facets)
    fig=go.Figure(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],
                             i=t[:,0],j=t[:,1],k=t[:,2],
                             color='#95a4b5',flatshading=True,opacity=1,
                             lighting=dict(ambient=.56,diffuse=.76,specular=.45,
                                           roughness=.27),name='Eje escalonado'))
    r=profile.max_diameter_mm/2
    for x,label in (((0.,'A'),(profile.length_mm,'B')) if show_supports else ()):
        circle=np.linspace(0,2*np.pi,60)
        fig.add_trace(go.Scatter3d(x=np.full(len(circle),x),
            y=1.14*r*np.cos(circle),z=1.14*r*np.sin(circle),mode='lines',
            line=dict(color='#44b9e5',width=5),hoverinfo='skip',showlegend=False))
        fig.add_trace(go.Scatter3d(x=[x],y=[0],z=[-1.75*r],
            text=[label],mode='text',showlegend=False))
    if critical_x_mm is not None:
        idx=min(len(profile.sections)-1,max(0,len(profile.sections)-1))
        for a,b,s,i in profile.spans():
            if a-1e-9<=critical_x_mm<=b+1e-9:
                idx=i-1
                break
        fig.add_trace(_circle_line(float(critical_x_mm),profile.sections[idx].diameter_mm/2*1.015))
    for k,force in enumerate(loads,1):
        fy=float(force.fy_n);fz=float(force.fz_n)
        m=math.hypot(fy,fz)
        if m==0:continue
        dy,dz=fy/m,fz/m
        x=float(force.x_mm)
        fig.add_trace(go.Scatter3d(x=[x,x],y=[-dy*3*r,-dy*1.02*r],
            z=[-dz*3*r,-dz*1.02*r],mode='lines',
            line=dict(color='#fb784c',width=7),showlegend=False,
            hovertemplate=f'Fy={fy:g} N · Fz={fz:g} N<extra></extra>'))
    ratio=(4.,1.,1.) if cad_view else (profile.length_mm,profile.max_diameter_mm,profile.max_diameter_mm)
    q=np.asarray(ratio,dtype=float);q=q/q.max()*4
    fig.update_layout(height=570,title='MECHDESIGN · modelo escalonado',
        paper_bgcolor='#10171f',font=dict(color='#e0e6ed'),
        margin=dict(l=0,r=0,t=48,b=0),showlegend=False,
        scene=dict(aspectmode='manual',aspectratio=dict(x=float(q[0]),y=float(q[1]),z=float(q[2])),
                   camera=dict(eye=dict(x=1.5,y=1.6,z=.9)),bgcolor='#10171f',
                   xaxis=dict(title='X (mm)'),yaxis=dict(title='Y (mm)'),zaxis=dict(title='Z (mm)')))
    return fig
