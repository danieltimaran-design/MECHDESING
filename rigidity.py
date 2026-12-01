"""MECHDESIGN v0.3: Euler-Bernoulli bending of a simply-supported uniform shaft.

The model uses two uncoupled transverse planes and point forces. With the
shaft axis x, the signed displacement components satisfy E I v_y'' = M_z,
E I v_z'' = M_y, consistent with mechdesign_core.py sign conventions.

F, R in N; x, L and displacement in mm; E in N/mm^2 (MPa); I in mm^4;
slopes in radians. Torque produces no transverse deflection in this model.
Maximum resultant displacement and maximum resultant slope are determined
from piecewise-polynomial stationary points, not just graph samples.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from math import pi, isfinite
import numpy as np
from numpy.polynomial import Polynomial as Poly
from mechdesign_core import (ShaftCase, validate, diagrams, evaluate,
                             find_minimum_diameter, D_MIN_MM, D_MAX_MM)


@dataclass(frozen=True)
class RigidityCriteria:
    young_gpa: float = 200.0
    max_deflection_mm: float = 0.50
    max_slope_mrad: float | None = None  # Optional additional restriction.


def validate_rigidity(criteria: RigidityCriteria) -> None:
    for title, value in [('Módulo de Young', criteria.young_gpa),
                         ('Deflexión admisible', criteria.max_deflection_mm)]:
        if not isfinite(value) or value <= 0:
            raise ValueError(f'{title}: debe ser positivo y finito.')
    if criteria.max_slope_mrad is not None:
        if not isfinite(criteria.max_slope_mrad) or criteria.max_slope_mrad <= 0:
            raise ValueError('Pendiente máxima admisible: debe ser positiva y finita.')


def inertia_mm4(diameter_mm: float) -> float:
    return pi * diameter_mm ** 4 / 64.0


def _normalized_polynomial(case: ShaftCase, reaction: float, component: str, left_t: float) -> Poly:
    """Bending displacement numerator in t=x/L on one load-free interval.

    v(t) = L**3 / (6*E*I) * P(t).
    """
    L = case.length_mm
    b = reaction + sum(getattr(force, component) * (1 - force.x_mm / L) ** 3
                       for force in case.loads)
    p = Poly([0.0, -b, 0.0, reaction])
    for force in case.loads:
        a = force.x_mm / L
        if a <= left_t + 1e-13:
            p = p + getattr(force, component) * Poly([-a, 1.0]) ** 3
    return p


def _candidate_points(case: ShaftCase, reactions: dict, derivative_order: int) -> list[float]:
    """Stationary points of |v|^2 or |dv/dx|^2, in normalized x/L."""
    L = case.length_mm
    knots = sorted({0.0, 1.0, *(force.x_mm / L for force in case.loads)})
    candidates = list(knots)
    for lo, hi in zip(knots[:-1], knots[1:]):
        py = _normalized_polynomial(case, reactions['RAy_N'], 'fy_n', lo)
        pz = _normalized_polynomial(case, reactions['RAz_N'], 'fz_n', lo)
        if derivative_order:
            py, pz = py.deriv(), pz.deriv()
        stationary = (py * py + pz * pz).deriv()
        if np.all(np.abs(stationary.coef) < 1e-11):
            continue
        for root in stationary.roots():
            if abs(root.imag) <= 1e-8 and lo - 1e-10 <= root.real <= hi + 1e-10:
                candidates.append(float(np.clip(root.real, lo, hi)))
    return candidates


def rigidity_analysis(case: ShaftCase, criteria: RigidityCriteria,
                      mechanics: dict | None = None, points: int = 801) -> dict:
    """Exact extrema for vector magnitudes, plotted with a regular sample."""
    validate(case)
    validate_rigidity(criteria)
    if points < 3:
        raise ValueError('Se requieren al menos 3 puntos de discretización.')
    mechanical = mechanics if mechanics is not None else diagrams(case)
    L = case.length_mm
    E = criteria.young_gpa * 1000.0
    I = inertia_mm4(case.diameter_mm)
    R = mechanical['reactions']
    t = np.linspace(0.0, 1.0, points)
    B_y = R['RAy_N'] + sum(f.fy_n * (1 - f.x_mm / L) ** 3 for f in case.loads)
    B_z = R['RAz_N'] + sum(f.fz_n * (1 - f.x_mm / L) ** 3 for f in case.loads)
    def plane_values(ts):
        ts = np.asarray(ts, dtype=float)
        y_num = R['RAy_N'] * ts**3 - B_y * ts
        z_num = R['RAz_N'] * ts**3 - B_z * ts
        sy_num = 3 * R['RAy_N'] * ts**2 - B_y
        sz_num = 3 * R['RAz_N'] * ts**2 - B_z
        for f in case.loads:
            r = np.maximum(ts - f.x_mm / L, 0.0)
            y_num += f.fy_n * r**3
            z_num += f.fz_n * r**3
            sy_num += 3 * f.fy_n * r**2
            sz_num += 3 * f.fz_n * r**2
        factor = L**3 / (6 * E * I)
        return (factor*y_num, factor*z_num,
                (factor/L)*sy_num, (factor/L)*sz_num)

    vy, vz, slope_y, slope_z = plane_values(t)
    displacement = np.hypot(vy, vz)
    slope = np.hypot(slope_y, slope_z)
    c_d = np.asarray(_candidate_points(case, R, 0))
    c_s = np.asarray(_candidate_points(case, R, 1))
    cy, cz, _, _ = plane_values(c_d)
    _, _, csy, csz = plane_values(c_s)
    id_defl = int(np.argmax(np.hypot(cy, cz)))
    id_slope = int(np.argmax(np.hypot(csy, csz)))
    max_d = float(np.hypot(cy[id_defl], cz[id_defl]))
    max_s = float(np.hypot(csy[id_slope], csz[id_slope]))
    passes_d = max_d <= criteria.max_deflection_mm * (1 + 1e-12)
    passes_s = (criteria.max_slope_mrad is None
                or 1000 * max_s <= criteria.max_slope_mrad * (1 + 1e-12))
    return {
        'x_mm': L*t, 'vy_mm': vy, 'vz_mm': vz, 'v_res_mm': displacement,
        'slope_y_rad': slope_y, 'slope_z_rad': slope_z, 'slope_res_rad': slope,
        'inertia_mm4': I, 'young_mpa': E,
        'max_deflection_mm': max_d, 'x_max_deflection_mm': L*float(c_d[id_defl]),
        'max_slope_rad': max_s, 'x_max_slope_mm': L*float(c_s[id_slope]),
        'pass_deflection': passes_d, 'pass_slope': passes_s,
        'passes_rigidity': passes_d and passes_s,
        'deflection_limit_mm': criteria.max_deflection_mm,
        'slope_limit_mrad': criteria.max_slope_mrad,
    }


def shear_diagrams(case: ShaftCase) -> dict:
    """Exact shear jumps at force positions; values apply to [x_i, x_{i+1})."""
    validate(case)
    L = case.length_mm
    R = diagrams(case, points=3)['reactions']
    xs = sorted({0.0, L, *(f.x_mm for f in case.loads)})
    vys, vzs = [], []
    for x in xs[:-1]:
        # Force at a given x affects shear directly to the right of x.
        vys.append(R['RAy_N'] + sum(f.fy_n for f in case.loads if f.x_mm <= x))
        vzs.append(R['RAz_N'] + sum(f.fz_n for f in case.loads if f.x_mm <= x))
    return {'x_knots_mm': np.asarray(xs), 'vy_n': np.asarray(vys),
            'vz_n': np.asarray(vzs)}


def find_combined_diameter(case: ShaftCase, criteria: RigidityCriteria,
                           strength_result: dict | None = None) -> dict:
    """Minimum by resistance + deflection (+ optional slope) for uniform shafts.

    Since the applied loads are diameter independent and E constant,
    transverse displacement and slope scale as d**(-4).
    """
    validate(case)
    validate_rigidity(criteria)
    mechanics = diagrams(case)
    if mechanics['m_critical_nmm'] == 0 and mechanics['torque_nmm'] == 0:
        raise ValueError('Sin momento ni torque no existe un diámetro mínimo por estas restricciones.')
    strength = strength_result if strength_result is not None else find_minimum_diameter(case)
    current_rig = rigidity_analysis(case, criteria, mechanics)
    d = case.diameter_mm
    d_defl = d * (current_rig['max_deflection_mm'] / criteria.max_deflection_mm) ** .25
    d_slope = 0.0
    if criteria.max_slope_mrad is not None:
        d_slope = d * (1000 * current_rig['max_slope_rad'] / criteria.max_slope_mrad) ** .25
    min_strength = strength['min_diameter_mm'] if strength['feasible'] else float('inf')
    required = max(D_MIN_MM, min_strength, d_defl, d_slope)
    if not strength['feasible'] or required > D_MAX_MM * (1 + 1e-12):
        return {'feasible': False, 'min_diameter_mm': None,
                'd_strength_mm': None if not strength['feasible'] else min_strength,
                'd_deflection_mm': d_defl, 'd_slope_mm': d_slope if criteria.max_slope_mrad else None,
                'evaluation': None, 'rigidity': None,
                'message': 'Los límites de resistencia y rigidez no pueden satisfacerse '
                           'simultáneamente en el intervalo de diámetros 2.79–254 mm.'}
    candidate = replace(case, diameter_mm=float(min(required, D_MAX_MM)))
    evaluation = evaluate(candidate, mechanics)
    rig = rigidity_analysis(candidate, criteria, mechanics)
    return {'feasible': bool(evaluation['passes_both'] and rig['passes_rigidity']),
            'min_diameter_mm': candidate.diameter_mm,
            'd_strength_mm': min_strength, 'd_deflection_mm': d_defl,
            'd_slope_mm': d_slope if criteria.max_slope_mrad is not None else None,
            'evaluation': evaluation, 'rigidity': rig,
            'message': 'Diámetro mínimo teórico según resistencia, deflexión y pendiente opcional; '
                       'faltan verificación dinámica, manufactura y criterios adicionales.'}
