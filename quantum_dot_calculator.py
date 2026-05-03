from dataclasses import dataclass
from enum import Enum
import math


class Material(Enum):
    CdSe = "CdSe"
    InP = "InP"


@dataclass
class MaterialParams:
    e_gap_bulk: float
    m_e_star: float
    m_h_star: float
    epsilon_r: float
    stokes_shift_nm: float


MATERIAL_PARAMS = {
    Material.CdSe: MaterialParams(
        e_gap_bulk=1.74,
        m_e_star=0.12,
        m_h_star=0.45,
        epsilon_r=10.6,
        stokes_shift_nm=25.0,
    ),
    Material.InP: MaterialParams(
        e_gap_bulk=1.35,
        m_e_star=0.08,
        m_h_star=0.45,
        epsilon_r=12.4,
        stokes_shift_nm=30.0,
    ),
}

H_BAR = 1.0545718e-34
M_E = 9.10938356e-31
E = 1.602176634e-19
EPSILON_0 = 8.8541878128e-12
EV_TO_NM = 1240.0


@dataclass
class QuantumDotResult:
    absorption_wavelength_nm: float
    emission_wavelength_nm: float
    band_gap_ev: float
    confinement_energy_ev: float
    coulomb_energy_ev: float


def calculate_quantum_dot(
    material: Material, diameter_nm: float
) -> QuantumDotResult:
    params = MATERIAL_PARAMS[material]
    
    radius_m = (diameter_nm / 2) * 1e-9
    
    m_reduced = (params.m_e_star * M_E * params.m_h_star * M_E) / (
        params.m_e_star * M_E + params.m_h_star * M_E
    )
    
    confinement_energy_j = (math.pi**2 * H_BAR**2) / (
        2 * m_reduced * radius_m**2
    )
    confinement_energy_ev = confinement_energy_j / E
    
    coulomb_energy_j = -(1.8 * E**2) / (
        4 * math.pi * params.epsilon_r * EPSILON_0 * radius_m
    )
    coulomb_energy_ev = coulomb_energy_j / E
    
    band_gap_ev = params.e_gap_bulk + confinement_energy_ev + coulomb_energy_ev
    
    absorption_wavelength_nm = EV_TO_NM / band_gap_ev
    
    emission_wavelength_nm = absorption_wavelength_nm + params.stokes_shift_nm
    
    return QuantumDotResult(
        absorption_wavelength_nm=round(absorption_wavelength_nm, 2),
        emission_wavelength_nm=round(emission_wavelength_nm, 2),
        band_gap_ev=round(band_gap_ev, 4),
        confinement_energy_ev=round(confinement_energy_ev, 4),
        coulomb_energy_ev=round(coulomb_energy_ev, 4),
    )
