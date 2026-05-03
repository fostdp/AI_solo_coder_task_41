from dataclasses import dataclass, field
from enum import Enum
from typing import List, Tuple, Optional
import math
from datetime import datetime


class OutputFormat(Enum):
    JSON = "json"
    CSV = "csv"


@dataclass
class SpectrumPoint:
    wavelength_nm: float
    intensity: float
    diameter_nm: Optional[float] = None


@dataclass
class SingleDiameterSpectrum:
    diameter_nm: float
    absorption_peak_nm: float
    emission_peak_nm: float
    absorption_spectrum: List[SpectrumPoint]
    emission_spectrum: List[SpectrumPoint]
    color_r: int
    color_g: int
    color_b: int
    color_hex: str
    color_name: str
    is_visible: bool
    spectrum_region: str


@dataclass
class BatchSpectrumResult:
    material: str
    start_diameter_nm: float
    end_diameter_nm: float
    step_nm: float
    total_points: int
    generated_at: str
    spectra: List[SingleDiameterSpectrum]
    combined_absorption: List[SpectrumPoint]
    combined_emission: List[SpectrumPoint]


GAUSSIAN_FWHM_NM = 30.0
SPECTRUM_RANGE_NM = 100.0
DEFAULT_INTENSITY = 1.0
SPECTRUM_POINTS = 200


def gaussian(
    wavelength: float, 
    peak_wavelength: float, 
    fwhm: float, 
    intensity: float = 1.0
) -> float:
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    exponent = -0.5 * ((wavelength - peak_wavelength) / sigma) ** 2
    return intensity * math.exp(exponent)


def generate_single_spectrum(
    peak_wavelength: float,
    fwhm: float = GAUSSIAN_FWHM_NM,
    range_nm: float = SPECTRUM_RANGE_NM,
    num_points: int = SPECTRUM_POINTS,
    diameter_nm: Optional[float] = None,
    intensity: float = DEFAULT_INTENSITY,
) -> List[SpectrumPoint]:
    start_wl = peak_wavelength - range_nm / 2
    end_wl = peak_wavelength + range_nm / 2
    step = (end_wl - start_wl) / (num_points - 1)
    
    spectrum = []
    for i in range(num_points):
        wl = start_wl + i * step
        int_val = gaussian(wl, peak_wavelength, fwhm, intensity)
        spectrum.append(SpectrumPoint(
            wavelength_nm=round(wl, 2),
            intensity=round(int_val, 6),
            diameter_nm=diameter_nm
        ))
    
    return spectrum


def generate_combined_spectrum(
    peaks: List[Tuple[float, float]],
    fwhm: float = GAUSSIAN_FWHM_NM,
    range_nm: float = 200.0,
    num_points: int = SPECTRUM_POINTS,
) -> List[SpectrumPoint]:
    if not peaks:
        return []
    
    all_wavelengths = [p[0] for p in peaks]
    min_wl = min(all_wavelengths) - range_nm / 2
    max_wl = max(all_wavelengths) + range_nm / 2
    
    step = (max_wl - min_wl) / (num_points - 1)
    
    spectrum = []
    for i in range(num_points):
        wl = min_wl + i * step
        total_intensity = 0.0
        for peak_wl, intensity in peaks:
            total_intensity += gaussian(wl, peak_wl, fwhm, intensity)
        spectrum.append(SpectrumPoint(
            wavelength_nm=round(wl, 2),
            intensity=round(total_intensity, 6)
        ))
    
    return spectrum


def spectrum_to_csv(spectrum: List[SpectrumPoint], include_diameter: bool = False) -> str:
    header = "wavelength_nm,intensity"
    if include_diameter:
        header += ",diameter_nm"
    
    lines = [header]
    for point in spectrum:
        line = f"{point.wavelength_nm},{point.intensity}"
        if include_diameter and point.diameter_nm is not None:
            line += f",{point.diameter_nm}"
        lines.append(line)
    
    return "\n".join(lines)


def batch_spectrum_to_csv(result: BatchSpectrumResult) -> str:
    lines = [
        "# Quantum Dot Batch Spectrum Simulation",
        f"# Material: {result.material}",
        f"# Diameter Range: {result.start_diameter_nm} - {result.end_diameter_nm} nm (step: {result.step_nm} nm)",
        f"# Generated at: {result.generated_at}",
        "",
        "=== Combined Absorption Spectrum ===",
        "wavelength_nm,absorption_intensity",
    ]
    
    for point in result.combined_absorption:
        lines.append(f"{point.wavelength_nm},{point.intensity}")
    
    lines.extend([
        "",
        "=== Combined Emission Spectrum ===",
        "wavelength_nm,emission_intensity",
    ])
    
    for point in result.combined_emission:
        lines.append(f"{point.wavelength_nm},{point.intensity}")
    
    lines.extend([
        "",
        "=== Individual Diameter Data ===",
        "diameter_nm,absorption_peak_nm,emission_peak_nm,color_r,color_g,color_b,color_hex,color_name,is_visible,region",
    ])
    
    for spec in result.spectra:
        lines.append(
            f"{spec.diameter_nm},{spec.absorption_peak_nm},{spec.emission_peak_nm},"
            f"{spec.color_r},{spec.color_g},{spec.color_b},{spec.color_hex},{spec.color_name},"
            f"{spec.is_visible},{spec.spectrum_region}"
        )
    
    lines.extend([
        "",
        "=== Detailed Spectra (Absorption) ===",
        "diameter_nm,wavelength_nm,absorption_intensity",
    ])
    
    for spec in result.spectra:
        for point in spec.absorption_spectrum:
            lines.append(f"{spec.diameter_nm},{point.wavelength_nm},{point.intensity}")
    
    lines.extend([
        "",
        "=== Detailed Spectra (Emission) ===",
        "diameter_nm,wavelength_nm,emission_intensity",
    ])
    
    for spec in result.spectra:
        for point in spec.emission_spectrum:
            lines.append(f"{spec.diameter_nm},{point.wavelength_nm},{point.intensity}")
    
    return "\n".join(lines)


def generate_diameter_range(
    start_nm: float,
    end_nm: float,
    step_nm: float
) -> List[float]:
    diameters = []
    current = start_nm
    while current <= end_nm + 1e-9:
        diameters.append(round(current, 6))
        current += step_nm
    return diameters


def normalize_spectrum(spectrum: List[SpectrumPoint]) -> List[SpectrumPoint]:
    if not spectrum:
        return spectrum
    
    max_intensity = max(p.intensity for p in spectrum)
    if max_intensity == 0:
        return spectrum
    
    return [
        SpectrumPoint(
            wavelength_nm=p.wavelength_nm,
            intensity=round(p.intensity / max_intensity, 6),
            diameter_nm=p.diameter_nm
        )
        for p in spectrum
    ]
