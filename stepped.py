"""MECHDESIGN v0.5: piecewise-constant solid shaft (nominal calculations).

X in mm, loads N, moments N*mm, E MPa. Bearing positions x=0 and x=L.
Euler-Bernoulli, linear elastic, zero support deflections, concentrated transverse
loads and constant mean torsion. Analytic integration of linear curvature
on load-free, constant-I intervals; extrema found on a dense grid.

Keyways and shoulder fillets are *NOT* resolved mechanically. Optional, USER-
SUPPLIED elastic Kt_b/Kts at each segment approximate notch effects; without
verified factors the displayed safety indices are NOMINAL, not design approval.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
import numpy as np
from mechdesign_core import ShaftCase, PointForce, SURFACES, RELIABILITY, size_factor, diagrams
from rigidity import RigidityCriteria, validate_rigidity

@dataclass(frozen=True)
class Section:
    length_mm: float
    diameter_mm: float
    kt_b: float = 1.0
    kt_t: float = 1.0

@dataclass(frozen=True)
class Keyway:
    section: int  # 1-based section number
    offset_mm: float
    length_mm: float
    width_mm: float
    depth_mm: float
    angle_deg: float = 0.0

@dataclass(frozen=True)
class ShaftProfile:
    sections: tuple[Section,...]
    keyways: tuple[Keyway,...] = ()

    @property
    def length_mm(self) -> float:
        return sum(s.length_mm for s in self.sections)

    @property
    def min_diameter_mm(self) -> float:
        return min(s.diameter_mm for s in self.sections)

    @property
    def max_diameter_mm(self) -> float:
        return max(s.diameter_mm for s in self.sections)

    @property
    def volume_mm3(self) -> float:
        # Ideal cylinders only; excludes any subtracted keyway volume.
        return sum(math.pi*s.diameter_mm**2*s.length_mm/4 for s in self.sections)

    def spans(self):
        result=[]
        x=0.
        for index,section in enumerate(self.sections,1):
            result.append((x,x+section.length_mm,section,index))
            x+=section.length_mm
        return result


def validate_profile(profile: ShaftProfile) -> None:
    if not 1 <= len(profile.sections) <= 12:
        raise ValueError('Debe haber entre 1 y 12 tramos.')
    for n,s in enumerate(profile.sections,1):
        vals=(s.length_mm,s.diameter_mm,s.kt_b,s.kt_t)
        if any(not math.isfinite(float(v)) for v in vals):
            raise ValueError(f'Tramo {n}: hay datos no finitos.')
        if s.length_mm <= 0 or not 2.79 <= s.diameter_mm <= 254.0:
            raise ValueError(f'Tramo {n}: longitud >0 y diámetro entre 2.79 y 254 mm.')
        if s.kt_b < 1 or s.kt_t < 1:
            raise ValueError(f'Tramo {n}: Kt y Kts deben ser ≥1.')
    if profile.length_mm > 100_000:
        raise ValueError('Longitud total mayor de 100.000 mm no admitida.')
    if len(profile.keyways)>24:
        raise ValueError('Máximo 24 chaveteros.')
    for idx,k in enumerate(profile.keyways,1):
        vals=(k.offset_mm,k.length_mm,k.width_mm,k.depth_mm,k.angle_deg)
        if any(not math.isfinite(float(v)) for v in vals):
            raise ValueError(f'Chavetero {idx}: dato no finito.')
        if not 1 <= k.section <= len(profile.sections):
            raise ValueError(f'Chavetero {idx}: número de tramo inválido.')
        s=profile.sections[k.section-1]
        if not (k.offset_mm>=0 and k.length_mm>0 and
                k.offset_mm+k.length_mm <= s.length_mm+1e-8):
            raise ValueError(f'Chavetero {idx}: fuera de la longitud del tramo.')
        if not (0 < k.width_mm < s.diameter_mm and 0 < k.depth_mm < s.diameter_mm/2):
            raise ValueError(f'Chavetero {idx}: ancho y profundidad incompatibles con el diámetro.')
    # Overlapping keyways in one slot direction may lead to undefined sketches;
    # CAD unions/cuts can still represent overlaps; profile semantics allow them.


def scale_profile(profile: ShaftProfile, factor: float) -> ShaftProfile:
    if not math.isfinite(factor) or factor<=0: raise ValueError('Factor de escala inválido.')
    # The axial dimensions and keyway dimensions remain fixed: this is a
    # sensitivity study, NOT validated optimization of a manufactured shaft.
    return replace(profile, sections=tuple(replace(s,diameter_mm=s.diameter_mm*factor)
                                          for s in profile.sections))


def _moment_components(case: ShaftCase, x: np.ndarray, r: dict) -> tuple[np.ndarray,np.ndarray]:
    mz = r['RAy_N']*x
    my = r['RAz_N']*x
    for f in case.loads:
        mz=mz+f.fy_n*np.maximum(x-f.x_mm,0.)
        my=my+f.fz_n*np.maximum(x-f.x_mm,0.)
    return mz,my


def _curve(x, curvature):
    """Integrate piecewise linearly varying curvature with v(0)=v(L)=0.

    On a single interval, v''(x) is linear; local integration is exact.
    """
    n=len(x); theta=np.zeros(n); v=np.zeros(n)
    for j in range(1,n):
        h=x[j]-x[j-1]
        theta[j]=theta[j-1]+h*(curvature[j-1]+curvature[j])/2
        v[j]=v[j-1]+h*theta[j-1]+h*h*(2*curvature[j-1]+curvature[j])/6
    correction=-v[-1]/x[-1]
    return v+correction*x,theta+correction


def stepped_rigidity(case: ShaftCase, profile: ShaftProfile, criteria: RigidityCriteria,
                      points: int=1601, mechanics:dict|None=None) -> dict:
    validate_profile(profile); validate_rigidity(criteria)
    if abs(profile.length_mm-case.length_mm)>1e-7:
        raise ValueError('La longitud de los tramos debe coincidir con la distancia entre apoyos.')
    if points < 60: raise ValueError('Mínimo 60 puntos para la evaluación de deformaciones.')
    charts= mechanics if mechanics is not None else diagrams(case)
    spans=profile.spans()
    breaks=sorted({0.,case.length_mm,*(a for a,b,s,i in spans),
                   *(b for a,b,s,i in spans),*(float(f.x_mm) for f in case.loads)})
    # Add at least 2 subdivisions per smooth interval, plus global samples.
    xs=np.unique(np.concatenate([np.linspace(0,case.length_mm,points),
                                  np.asarray(breaks),
                                  np.asarray([(a+b)/2 for a,b in zip(breaks[:-1],breaks[1:])])]))
    mids=(xs[:-1]+xs[1:])/2
    diam_mid=np.array([next(s.diameter_mm for a,b,s,i in spans if a-1e-8<=v<b+1e-8)
                       for v in mids])
    E=criteria.young_gpa*1000
    I_mid=math.pi*diam_mid**4/64
    mz,my=_moment_components(case,xs,charts['reactions'])
    # Integrate each interval using its own constant I, with exact end moments.
    def integrate_plane(moment):
        curv0=moment[:-1]/(E*I_mid)
        curv1=moment[1:]/(E*I_mid)
        # End curvature may jump at a diameter discontinuity; _curve accepts
        # a single curvature array, so explicitly integrate interval by interval.
        theta=np.zeros(len(xs)); v=np.zeros(len(xs))
        for j,h in enumerate(np.diff(xs),1):
            theta[j]=theta[j-1]+h*(curv0[j-1]+curv1[j-1])/2
            v[j]=v[j-1]+h*theta[j-1]+h*h*(2*curv0[j-1]+curv1[j-1])/6
        c=-v[-1]/xs[-1]
        return v+c*xs,theta+c
    vy,sy=integrate_plane(mz)
    vz,sz=integrate_plane(my)
    deflection=np.hypot(vy,vz)
    slope=np.hypot(sy,sz)
    i_max=int(np.argmax(deflection))
    j_max=int(np.argmax(slope))
    passes_d=float(deflection[i_max])<=criteria.max_deflection_mm*(1+1e-10)
    passes_s=(criteria.max_slope_mrad is None or
              float(slope[j_max])*1000<=criteria.max_slope_mrad*(1+1e-10))
    return {
        'x_mm':xs,'vy_mm':vy,'vz_mm':vz,'v_res_mm':deflection,
        'slope_y_rad':sy,'slope_z_rad':sz,'slope_res_rad':slope,
        'inertia_mm4':None,'young_mpa':E,
        'max_deflection_mm':float(deflection[i_max]),
        'x_max_deflection_mm':float(xs[i_max]),
        'max_slope_rad':float(slope[j_max]),
        'x_max_slope_mm':float(xs[j_max]),
        'pass_deflection':passes_d,'pass_slope':passes_s,
        'passes_rigidity':passes_d and passes_s,
        'deflection_limit_mm':criteria.max_deflection_mm,
        'slope_limit_mrad':criteria.max_slope_mrad,
        'method':'integración por tramos de M/(EI); máximos numéricos muestreados'
    }


def stepped_strength(case:ShaftCase, profile:ShaftProfile, mechanics:dict|None=None) -> dict:
    """Find nominal max utilization along EVERY section, including both shoulder sides.

    Kt values are USER INPUT, not computed from shoulder/keyway geometry.
    Corrected Se uses each section's nominal diameter. Keyway cutouts do not
    reduce exact section properties (not a validated stress concentration model).
    """
    validate_profile(profile)
    charts=mechanics if mechanics is not None else diagrams(case)
    r=charts['reactions']; T=charts['torque_nmm']; rows=[]
    a,b=SURFACES[case.surface]
    ka=min(1.,a*case.sut_mpa**b)
    ke=RELIABILITY[case.reliability]
    se_prime=min(.5*case.sut_mpa,700.)
    for x0,x1,s,idx in profile.spans():
        candidate_x=sorted({x0,x1,*(f.x_mm for f in case.loads if x0<=f.x_mm<=x1)})
        mz,my=_moment_components(case,np.array(candidate_x,dtype=float),r)
        for x,m in zip(candidate_x,np.hypot(mz,my)):
            kf=1+case.q_b*(s.kt_b-1)
            kfs=1+case.q_t*(s.kt_t-1)
            se=se_prime*ka*size_factor(s.diameter_mm)*ke
            sigma_a=32*kf*m/(math.pi*s.diameter_mm**3)
            tau_m=16*kfs*T/(math.pi*s.diameter_mm**3)
            mean_eq=math.sqrt(3)*tau_m
            nf=(1/(sigma_a/se+mean_eq/case.sut_mpa)
                if (sigma_a or mean_eq) else math.inf)
            sigma_b0=32*s.kt_b*m/(math.pi*s.diameter_mm**3)
            tau0=16*s.kt_t*T/(math.pi*s.diameter_mm**3)
            vm=math.hypot(sigma_b0,math.sqrt(3)*tau0)
            ns=case.sy_mpa/vm if vm else math.inf
            rows.append({'section':idx,'x_mm':float(x),'diameter_mm':s.diameter_mm,
                         'm_nmm':float(m),'n_static':ns,'n_fatigue':nf,'se_mpa':se,
                         'sigma_a_equiv_mpa':sigma_a,'sigma_m_equiv_mpa':mean_eq,
                         'sigma_vm_mpa':vm,'kf':kf,'kfs':kfs,'kt_b':s.kt_b,'kt_t':s.kt_t})
    critical=min(rows,key=lambda row:min(row['n_static']/case.target_n_static,
                                         row['n_fatigue']/case.target_n_fatigue))
    min_ns=min(row['n_static'] for row in rows)
    min_nf=min(row['n_fatigue'] for row in rows)
    has_shoulder=any(abs(profile.sections[i].diameter_mm-profile.sections[i-1].diameter_mm)>1e-9
                     for i in range(1,len(profile.sections)))
    # Full feature approval is NOT possible without verified notches & FE checks.
    return {'rows':rows, 'critical':critical,
            'n_static':min_ns, 'n_fatigue':min_nf,
            'passes_static':min_ns>=case.target_n_static,
            'passes_fatigue':min_nf>=case.target_n_fatigue,
            'passes_both':min_ns>=case.target_n_static and min_nf>=case.target_n_fatigue,
            'unverified_features':has_shoulder or bool(profile.keyways),
            'm_nmm':charts['m_critical_nmm'],'torque_nmm':T,
            'x_critical_mm':critical['x_mm'],
            'se_mpa':critical['se_mpa'],'sigma_a_equiv_mpa':critical['sigma_a_equiv_mpa'],
            'sigma_m_equiv_mpa':critical['sigma_m_equiv_mpa'],'sigma_vm_mpa':critical['sigma_vm_mpa'],
            'ka':ka,'kb':size_factor(critical['diameter_mm']),'ke':ke,
            'kf':critical['kf'],'kfs':critical['kfs'],
            'mass_kg':profile.volume_mm3*7.85e-6,
            'note':'Índices nominales con Kt/Kts ingresados por el usuario. Hombros y ranuras no están validados.'}


def scale_requirement(case:ShaftCase, profile:ShaftProfile, criteria:RigidityCriteria,
                      atol:float=.001) -> dict:
    """Scale *all* diameters while keeping lengths unchanged; an indicative study.

    Scale is limited to nominal diameters in the valid Marin size-factor range.
    Keyways remain dimensionally unchanged and their real stress effects are
    omitted, hence the result never constitutes an approved optimum.
    """
    validate_profile(profile)
    lower=max(2.79/s.diameter_mm for s in profile.sections)
    # Preserve slot width/depth validation as diameters change (slot size remains fixed).
    for k in profile.keyways:
        seg=profile.sections[k.section-1]
        lower=max(lower,1.02*k.width_mm/seg.diameter_mm,
                  2.02*k.depth_mm/seg.diameter_mm)
    upper=min(254/s.diameter_mm for s in profile.sections)
    if lower>upper:
        return {'feasible':False,'scale':None,
                'message':'No existe escala compatible con límites de tamaño y chaveteros.'}
    def check(scale):
        p=scale_profile(profile,scale)
        strength=stepped_strength(case,p)
        rig=stepped_rigidity(case,p,criteria,points=701)
        return strength['passes_both'] and rig['passes_rigidity']
    if not check(upper):
        return {'feasible':False,'scale':None,'message':'La escala requerida excede el intervalo permitido.'}
    if check(lower):
        ans=lower
    else:
        lo,hi=lower,upper
        while hi-lo > atol:
            mid=(lo+hi)/2
            if check(mid):hi=mid
            else:lo=mid
        ans=hi
    return {'feasible':True,'scale':ans,'profile':scale_profile(profile,ans),
            'message':'Escala preliminar geométrica; NO valida concentraciones ni ranuras.'}
