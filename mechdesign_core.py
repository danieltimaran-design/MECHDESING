"""MECHDESIGN v0.1 — analytical simply supported solid rotating shaft.

Loads are transverse point loads Fy and Fz (N), at positions x (mm).
A and B support locations are x=0 and x=L (mm). Fixed plane forces
create fully-reversed bending on a rotating shaft; transmitted torque is
constant across the considered span and acts as mean torsion. No thrust,
distributed loading, overhang, deflection, or speed-dependent effects.

Units: input force N; lengths mm; moments N*mm; strength MPa=N/mm².
This tool is educational and does not certify an engineering design.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import pi, sqrt, isfinite, inf
import numpy as np

SURFACES = {
    "Rectificado": (1.58, -0.085),
    "Maquinado o estirado en frío": (4.51, -0.265),
    "Laminado en caliente": (57.7, -0.718),
    "Forjado": (272.0, -0.995),
}
RELIABILITY = {"50 %": 1.0, "90 %": 0.897, "95 %": 0.868, "99 %": 0.814, "99.9 %": 0.753}
D_MIN_MM = 2.79
D_MAX_MM = 254.0

@dataclass(frozen=True)
class PointForce:
    x_mm: float
    fy_n: float
    fz_n: float

@dataclass(frozen=True)
class ShaftCase:
    length_mm: float
    diameter_mm: float
    loads: tuple[PointForce, ...]
    power_kw: float = 0.0
    rpm: float = 1500.0
    sut_mpa: float = 625.0
    sy_mpa: float = 530.0
    surface: str = "Maquinado o estirado en frío"
    reliability: str = "99 %"
    kt_b: float = 1.0
    kt_t: float = 1.0
    q_b: float = 1.0
    q_t: float = 1.0
    target_n_fatigue: float = 1.8
    target_n_static: float = 1.5


def _require_finite(name: str, x: float) -> None:
    if not isfinite(float(x)):
        raise ValueError(f"{name}: debe ser un número finito.")


def validate(case: ShaftCase) -> None:
    scalars = {"Longitud":case.length_mm, "Diámetro":case.diameter_mm,
               "Potencia":case.power_kw,"Velocidad":case.rpm,
               "Sut":case.sut_mpa,"Sy":case.sy_mpa,
               "Kt flexión":case.kt_b,"Kt torsión":case.kt_t,
               "q flexión":case.q_b,"q torsión":case.q_t,
               "n requerido fatiga":case.target_n_fatigue,
               "n requerido estático":case.target_n_static}
    for name, value in scalars.items(): _require_finite(name, value)
    if case.length_mm <= 0: raise ValueError("La longitud debe ser positiva.")
    if not (D_MIN_MM <= case.diameter_mm <= D_MAX_MM):
        raise ValueError(f"El diámetro debe estar entre {D_MIN_MM} y {D_MAX_MM} mm (validez del modelo de tamaño).")
    if case.power_kw < 0 or case.rpm <= 0: raise ValueError("Se requiere potencia no negativa y rpm positiva.")
    if case.sut_mpa <= 0 or case.sy_mpa <= 0 or case.sy_mpa > case.sut_mpa:
        raise ValueError("Las resistencias deben ser positivas y Sy <= Sut.")
    if case.surface not in SURFACES: raise ValueError("Condición superficial inválida.")
    if case.reliability not in RELIABILITY: raise ValueError("Confiabilidad inválida.")
    if case.kt_b < 1 or case.kt_t < 1: raise ValueError("Kt debe ser >= 1.")
    if not 0 <= case.q_b <= 1 or not 0 <= case.q_t <= 1:
        raise ValueError("Las sensibilidades q deben encontrarse entre 0 y 1.")
    if case.target_n_fatigue <= 0 or case.target_n_static <= 0:
        raise ValueError("Los factores de seguridad objetivo deben ser positivos.")
    if len(case.loads) > 30: raise ValueError("Máximo 30 fuerzas puntuales.")
    for i, f in enumerate(case.loads, start=1):
        for n,v in (("x",f.x_mm),("Fy",f.fy_n),("Fz",f.fz_n)):
            _require_finite(f"Fuerza {i} {n}",v)
        if not 0 <= f.x_mm <= case.length_mm:
            raise ValueError(f"La fuerza {i} está fuera del eje entre los apoyos.")


def torque_nmm(power_kw: float, rpm: float) -> float:
    if rpm <= 0 or power_kw < 0: raise ValueError("rpm debe ser >0 y potencia >=0")
    return 60_000_000.0 * power_kw / (2*pi*rpm)  # 1000 W/kW x 1000 mm/m


def reactions(case: ShaftCase) -> dict[str, float]:
    validate(case)
    L = case.length_mm
    ray = -sum(f.fy_n*(L-f.x_mm)/L for f in case.loads)
    rby = -sum(f.fy_n*f.x_mm/L for f in case.loads)
    raz = -sum(f.fz_n*(L-f.x_mm)/L for f in case.loads)
    rbz = -sum(f.fz_n*f.x_mm/L for f in case.loads)
    return {"RAy_N":ray, "RBy_N":rby, "RAz_N":raz, "RBz_N":rbz}


def diagrams(case: ShaftCase, points: int=801) -> dict:
    """Moment extrema are calculated at load locations, not from grid sampling."""
    r = reactions(case)
    L=case.length_mm
    grid = np.linspace(0, L, points)
    critical_positions=np.array(sorted({0.0,L,*(float(f.x_mm) for f in case.loads)}))

    def moment_at(xs: np.ndarray):
        mz=r["RAy_N"]*xs
        my=r["RAz_N"]*xs
        for f in case.loads:
            mz=mz+f.fy_n*np.maximum(xs-f.x_mm,0)
            my=my+f.fz_n*np.maximum(xs-f.x_mm,0)
        return mz,my

    mz,my=moment_at(grid)
    mz_c,my_c=moment_at(critical_positions)
    m_c=np.hypot(my_c,mz_c)
    max_index=int(np.argmax(m_c))
    return {
      "x_mm":grid,"my_nmm":my,"mz_nmm":mz,"m_res_nmm":np.hypot(my,mz),
      "x_critical_mm":float(critical_positions[max_index]),
      "m_critical_nmm":float(m_c[max_index]),"my_critical_nmm":float(my_c[max_index]),
      "mz_critical_nmm":float(mz_c[max_index]),"reactions":r,
      "torque_nmm":torque_nmm(case.power_kw,case.rpm)
    }


def size_factor(d_mm:float)->float:
    if not D_MIN_MM <= d_mm <= D_MAX_MM:
        raise ValueError(f"Diámetro fuera del intervalo {D_MIN_MM}–{D_MAX_MM} mm.")
    if d_mm <= 51: return 1.24*d_mm**(-0.107)
    return 1.51*d_mm**(-0.157)


def evaluate(case:ShaftCase, precomputed:dict|None=None)->dict:
    validate(case)
    charts=precomputed if precomputed is not None else diagrams(case)
    d=case.diameter_mm
    M=charts["m_critical_nmm"]
    T=charts["torque_nmm"]
    a,b=SURFACES[case.surface]
    ka=min(1.0,a*case.sut_mpa**b)
    kb=size_factor(d)
    ke=RELIABILITY[case.reliability]
    se_prime=min(0.5*case.sut_mpa,700.0)
    se=se_prime*ka*kb*ke
    kf=1+case.q_b*(case.kt_b-1)
    kfs=1+case.q_t*(case.kt_t-1)
    sigma_a=32*kf*M/(pi*d**3)
    tau_m=16*kfs*T/(pi*d**3)
    sigma_a_equiv=sigma_a
    sigma_m_equiv=sqrt(3)*tau_m
    fatigue_usage=sigma_a_equiv/se+sigma_m_equiv/case.sut_mpa
    n_fatigue=inf if fatigue_usage==0 else 1/fatigue_usage
    # First-cycle check uses Kt for elastic peak, not Kf. Conservative
    # for yield assessment, within linear-elastic stress approach.
    sigma_static=32*case.kt_b*M/(pi*d**3)
    tau_static=16*case.kt_t*T/(pi*d**3)
    sigma_vm=sqrt(sigma_static**2 + 3*tau_static**2)
    n_static=inf if sigma_vm==0 else case.sy_mpa/sigma_vm
    # material mass: reference generic carbon steel density, assumed not design input
    mass_kg=7850*pi*(d/1000)**2/4*(case.length_mm/1000)
    return {
       "m_nmm":M,"torque_nmm":T,"x_critical_mm":charts["x_critical_mm"],
       "kf":kf,"kfs":kfs,"ka":ka,"kb":kb,"ke":ke,"se_prime_mpa":se_prime,
       "se_mpa":se,"sigma_a_mpa":sigma_a,"tau_m_mpa":tau_m,
       "sigma_a_equiv_mpa":sigma_a_equiv,"sigma_m_equiv_mpa":sigma_m_equiv,
       "sigma_vm_mpa":sigma_vm,"n_fatigue":n_fatigue,"n_static":n_static,
       "passes_fatigue":n_fatigue>=case.target_n_fatigue,
       "passes_static":n_static>=case.target_n_static,
       "passes_both":n_fatigue>=case.target_n_fatigue and n_static>=case.target_n_static,
       "mass_kg":mass_kg,"reactions":charts["reactions"]
    }


def find_minimum_diameter(case:ShaftCase, tolerance_mm:float=0.01)->dict:
    """Monotone diameter search for n_fatigue/n_static targets.

    Returns feasibility within 2.79..254 mm, not a manufacturing diameter.
    """
    validate(case)
    if tolerance_mm<=0: raise ValueError("La tolerancia debe ser positiva.")
    charts=diagrams(case)
    if charts["m_critical_nmm"] == 0 and charts["torque_nmm"] == 0:
        raise ValueError("No existen cargas ni torque; el diámetro no queda determinado por resistencia.")
    from dataclasses import replace
    lower=replace(case,diameter_mm=D_MIN_MM)
    upper=replace(case,diameter_mm=D_MAX_MM)
    if not evaluate(upper,charts)["passes_both"]:
        return {"feasible":False,"min_diameter_mm":None,"evaluation":evaluate(upper,charts),
                "message":"No se satisfacen ambos criterios en el intervalo 2.79-254 mm."}
    if evaluate(lower,charts)["passes_both"]:
        return {"feasible":True,"min_diameter_mm":D_MIN_MM,"evaluation":evaluate(lower,charts),
                "message":"El diámetro mínimo corresponde al límite inferior del modelo."}
    lo,hi=D_MIN_MM,D_MAX_MM
    while hi-lo>tolerance_mm:
        mid=(lo+hi)/2
        if evaluate(replace(case,diameter_mm=mid),charts)["passes_both"]:hi=mid
        else:lo=mid
    final=replace(case,diameter_mm=hi)
    return {"feasible":True,"min_diameter_mm":hi,"evaluation":evaluate(final,charts),
            "message":"Diámetro teórico mínimo por resistencia; seleccione una medida comercial superior."}
