"""Nominal engineering analysis for recognized imported STEP shafts.

Two transverse pin/roller equivalent supports at arbitrary axial positions A<B.
Includes overhangs via statics and piecewise Euler-Bernoulli integration with
v(A)=v(B)=0. Constant distributed transmission torque is an assumption,
not inferred from CAD. Strength is based on nominal circular solid sections,
with user-supplied Kt values; real keyways and bearings need specific checks.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import pi,sqrt,inf,isfinite
import numpy as np
from mechdesign_core import ShaftCase, PointForce, SURFACES, RELIABILITY, size_factor, torque_nmm, validate
from stepped import ShaftProfile, validate_profile
from rigidity import RigidityCriteria, validate_rigidity


@dataclass(frozen=True)
class ImportedCase:
    shaft: ShaftCase
    profile: ShaftProfile
    support_a_mm: float
    support_b_mm: float
    criteria: RigidityCriteria


def validate_imported(case:ImportedCase):
    shaft,profile=case.shaft,case.profile
    validate(shaft);validate_profile(profile);validate_rigidity(case.criteria)
    if not abs(profile.length_mm-shaft.length_mm)<max(.05,shaft.length_mm*1e-6):
        raise ValueError('La suma de tramos debe coincidir con la longitud del eje del caso.')
    a,b=case.support_a_mm,case.support_b_mm
    if not (isfinite(a) and isfinite(b) and 0<=a<b<=shaft.length_mm):
        raise ValueError('Los apoyos requieren 0 ≤ A < B ≤ L.')
    if b-a<max(.1,shaft.length_mm*.01):
        raise ValueError('Los apoyos están demasiado próximos; separa A y B al menos un 1 % de la longitud.')


def solve_reactions(case:ImportedCase):
    validate_imported(case)
    forces=case.shaft.loads;a=case.support_a_mm;b=case.support_b_mm
    def one(comp):
        rb=-sum(comp(f)*(f.x_mm-a) for f in forces)/(b-a)
        ra=-sum(comp(f) for f in forces)-rb
        return ra,rb
    ray,rby=one(lambda f:f.fy_n)
    raz,rbz=one(lambda f:f.fz_n)
    return {'RAy_N':ray,'RBy_N':rby,'RAz_N':raz,'RBz_N':rbz}


def _bending(case,xx,reactions):
    x=np.asarray(xx,dtype=float)
    a,b=case.support_a_mm,case.support_b_mm
    mz=reactions['RAy_N']*np.maximum(x-a,0.)+reactions['RBy_N']*np.maximum(x-b,0.)
    my=reactions['RAz_N']*np.maximum(x-a,0.)+reactions['RBz_N']*np.maximum(x-b,0.)
    for force in case.shaft.loads:
        mz=mz+force.fy_n*np.maximum(x-force.x_mm,0.)
        my=my+force.fz_n*np.maximum(x-force.x_mm,0.)
    return mz,my


def _shear(case,x,reactions):
    # Cross-sections immediately after loads: useful for STEP diagrams.
    x=np.asarray(x,dtype=float)
    vy=np.where(x>=case.support_a_mm,reactions['RAy_N'],0.)+np.where(x>=case.support_b_mm,reactions['RBy_N'],0.)
    vz=np.where(x>=case.support_a_mm,reactions['RAz_N'],0.)+np.where(x>=case.support_b_mm,reactions['RBz_N'],0.)
    for f in case.shaft.loads:
        vy=vy+np.where(x>=f.x_mm,f.fy_n,0.)
        vz=vz+np.where(x>=f.x_mm,f.fz_n,0.)
    return vy,vz


def _beam_grid(case:ImportedCase, samples=1601):
    L=case.shaft.length_mm
    bounds={0.,L,case.support_a_mm,case.support_b_mm,
            *(f.x_mm for f in case.shaft.loads)}
    for a,b,_,_ in case.profile.spans():bounds.update((a,b))
    knots=sorted(bounds)
    return np.unique(np.concatenate((np.linspace(0,L,samples),np.asarray(knots,dtype=float),
                         np.asarray([(a+b)/2 for a,b in zip(knots[:-1],knots[1:])]))))


def _supports_zero_displacements(x,y,thetaa,a,b):
    # Grid has both support positions; no approximation for boundary values.
    va=np.interp(a,x,y);vb=np.interp(b,x,y)
    c1=-(vb-va)/(b-a);c0=-va-c1*a
    return y+c0+c1*x,thetaa+c1


def _integrate_piecewise(xs, M, inertia_intervals, young_mpa, a, b):
    curv0=M[:-1]/(young_mpa*inertia_intervals)
    curv1=M[1:]/(young_mpa*inertia_intervals)
    theta=np.zeros(len(xs),dtype=float);v=np.zeros(len(xs),dtype=float)
    for j,h in enumerate(np.diff(xs),1):
        theta[j]=theta[j-1]+h*(curv0[j-1]+curv1[j-1])/2
        v[j]=v[j-1]+h*theta[j-1]+h*h*(2*curv0[j-1]+curv1[j-1])/6
    return _supports_zero_displacements(xs,v,theta,a,b)


def analyze_imported(case:ImportedCase,samples:int=1601):
    validate_imported(case)
    if samples<150:raise ValueError('Se requieren al menos 150 puntos de muestreo.')
    shaft=case.shaft;profile=case.profile
    r=solve_reactions(case)
    xs=_beam_grid(case,samples)
    mz,my=_bending(case,xs,r)
    moment=np.hypot(my,mz)
    shear_y,shear_z=_shear(case,xs,r)
    spans=profile.spans()
    # Intervals never cross a step because the grid contains all boundaries.
    xm=(xs[:-1]+xs[1:])/2
    diameters=np.array([next(s.diameter_mm for x0,x1,s,n in spans
                        if x0-1e-7<=x<=x1+1e-7) for x in xm])
    inertia=pi*diameters**4/64
    E=case.criteria.young_gpa*1000.
    vy,ty=_integrate_piecewise(xs,mz,inertia,E,case.support_a_mm,case.support_b_mm)
    vz,tz=_integrate_piecewise(xs,my,inertia,E,case.support_a_mm,case.support_b_mm)
    deflection=np.hypot(vy,vz)
    slope=np.hypot(ty,tz)
    idef=int(np.argmax(deflection));islope=int(np.argmax(slope))
    d_max=float(deflection[idef]);s_max=float(slope[islope])
    pass_def=d_max<=case.criteria.max_deflection_mm*(1+1e-10)
    pass_slope=(case.criteria.max_slope_mrad is None or
                s_max*1000<=case.criteria.max_slope_mrad*(1+1e-10))
    T=torque_nmm(shaft.power_kw,shaft.rpm)
    k_a_b=SURFACES[shaft.surface];ka=min(1.,k_a_b[0]*shaft.sut_mpa**k_a_b[1]);ke=RELIABILITY[shaft.reliability]
    se0=min(.5*shaft.sut_mpa,700.)
    # Include both sides of shoulders, all loads and supports as candidate sections.
    points={0.,shaft.length_mm,case.support_a_mm,case.support_b_mm,
            *(f.x_mm for f in shaft.loads)}
    strength_rows=[]
    for lo,hi,s,n in spans:
        critical_points=sorted({lo,hi,*(v for v in points if lo<=v<=hi)})
        mmz,mmy=_bending(case,np.array(critical_points),r)
        for x,m in zip(critical_points,np.hypot(mmz,mmy)):
            kb=size_factor(s.diameter_mm)
            se=se0*ka*kb*ke
            kt_b,kt_t=s.kt_b,s.kt_t
            kf=1+shaft.q_b*(kt_b-1)
            kfs=1+shaft.q_t*(kt_t-1)
            sigma_a=32*kf*m/(pi*s.diameter_mm**3)
            tau_mean=16*kfs*T/(pi*s.diameter_mm**3)
            sigma_m=sqrt(3)*tau_mean
            fu=sigma_a/se+sigma_m/shaft.sut_mpa
            nf=inf if not fu else 1/fu
            vm=sqrt((32*kt_b*m/(pi*s.diameter_mm**3))**2+
                    3*(16*kt_t*T/(pi*s.diameter_mm**3))**2)
            ns=inf if not vm else shaft.sy_mpa/vm
            strength_rows.append({'tramo':n,'x_mm':float(x),'d_mm':s.diameter_mm,
                       'momento_nmm':float(m),'n_estatico':ns,'n_fatiga':nf,
                       'sigma_alternante_mpa':sigma_a,'sigma_media_eq_mpa':sigma_m,
                       'von_mises_mpa':vm,'se_mpa':se,'Kt':kt_b,'Kts':kt_t})
    worst=min(strength_rows,key=lambda e:min(e['n_estatico']/shaft.target_n_static,
                                                  e['n_fatiga']/shaft.target_n_fatigue))
    min_ns=min(row['n_estatico'] for row in strength_rows)
    min_nf=min(row['n_fatiga'] for row in strength_rows)
    pass_res=min_ns>=shaft.target_n_static and min_nf>=shaft.target_n_fatigue
    return {
        'x_mm':xs,'shear_y_n':shear_y,'shear_z_n':shear_z,
        'my_nmm':my,'mz_nmm':mz,'magnitude_moment_nmm':moment,
        'vy_mm':vy,'vz_mm':vz,'deflection_mm':deflection,
        'slope_y_rad':ty,'slope_z_rad':tz,'slope_rad':slope,
        'max_moment_nmm':float(max(moment)),
        'max_deflection_mm':d_max,'x_max_deflection_mm':float(xs[idef]),
        'max_slope_mrad':s_max*1000,'x_max_slope_mm':float(xs[islope]),
        'n_static':min_ns,'n_fatigue':min_nf,'critical_row':worst,
        'rows':strength_rows,'reactions':r,'torque_nmm':T,
        'passes_strength':pass_res,'passes_deflection':pass_def,'passes_slope':pass_slope,
        'passes_nominal':pass_res and pass_def and pass_slope,
        'young_mpa':E,'mass_kg_ideal':profile.volume_mm3*7.85e-6,
        'assumptions':(
           'Dos apoyos puntuales ideales sin rigidez de rodamiento; admite voladizos.',
           'Viga Euler-Bernoulli, E uniforme, pequeñas deformaciones, I(x) circular ideal.',
           'Flexión alternante de un eje rotativo, torque medio constante; Goodman modificado.',
           'Kt/Kts suministrados por el usuario; sin comprobación de chaveteros, filetes, pandeo ni resonancia.',
           'La sección de eje importado se aproxima por cilindros macizos coaxiales confirmados.',
        )
    }
