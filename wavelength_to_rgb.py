from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class SpectrumRegion(Enum):
    ULTRAVIOLET = "ultraviolet"
    VISIBLE = "visible"
    INFRARED = "infrared"


@dataclass
class RGB:
    r: int
    g: int
    b: int
    is_visible: bool = True
    region: SpectrumRegion = SpectrumRegion.VISIBLE
    
    def to_tuple(self) -> Tuple[int, int, int]:
        return (self.r, self.g, self.b)
    
    def to_hex(self) -> str:
        return f"#{self.r:02X}{self.g:02X}{self.b:02X}"


def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))


def wavelength_to_rgb(wavelength_nm: float, gamma: float = 0.8) -> RGB:
    MIN_WAVELENGTH = 380.0
    MAX_WAVELENGTH = 780.0
    
    if wavelength_nm < MIN_WAVELENGTH:
        return RGB(
            r=128, g=0, b=128,
            is_visible=False,
            region=SpectrumRegion.ULTRAVIOLET
        )
    
    if wavelength_nm > MAX_WAVELENGTH:
        return RGB(
            r=128, g=0, b=0,
            is_visible=False,
            region=SpectrumRegion.INFRARED
        )
    
    wavelength = wavelength_nm
    
    r, g, b = 0.0, 0.0, 0.0
    
    if wavelength >= 380.0 and wavelength < 440.0:
        r = -(wavelength - 440.0) / (440.0 - 380.0)
        g = 0.0
        b = 1.0
    elif wavelength >= 440.0 and wavelength < 490.0:
        r = 0.0
        g = (wavelength - 440.0) / (490.0 - 440.0)
        b = 1.0
    elif wavelength >= 490.0 and wavelength < 510.0:
        r = 0.0
        g = 1.0
        b = -(wavelength - 510.0) / (510.0 - 490.0)
    elif wavelength >= 510.0 and wavelength < 580.0:
        r = (wavelength - 510.0) / (580.0 - 510.0)
        g = 1.0
        b = 0.0
    elif wavelength >= 580.0 and wavelength < 645.0:
        r = 1.0
        g = -(wavelength - 645.0) / (645.0 - 580.0)
        b = 0.0
    elif wavelength >= 645.0 and wavelength <= 780.0:
        r = 1.0
        g = 0.0
        b = 0.0
    
    r = clamp(r, 0.0, 1.0)
    g = clamp(g, 0.0, 1.0)
    b = clamp(b, 0.0, 1.0)
    
    factor = 1.0
    if wavelength >= 380.0 and wavelength < 420.0:
        factor = 0.3 + 0.7 * (wavelength - 380.0) / (420.0 - 380.0)
    elif wavelength >= 420.0 and wavelength < 700.0:
        factor = 1.0
    elif wavelength >= 700.0 and wavelength <= 780.0:
        factor = 0.3 + 0.7 * (780.0 - wavelength) / (780.0 - 700.0)
    
    factor = clamp(factor, 0.0, 1.0)
    
    def gamma_correct(value: float, gamma_val: float, factor_val: float) -> float:
        if value <= 0.0:
            return 0.0
        corrected = pow(value * factor_val, gamma_val)
        return clamp(corrected, 0.0, 1.0)
    
    r = gamma_correct(r, gamma, factor)
    g = gamma_correct(g, gamma, factor)
    b = gamma_correct(b, gamma, factor)
    
    r_int = round(r * 255)
    g_int = round(g * 255)
    b_int = round(b * 255)
    
    r_int = int(clamp(r_int, 0, 255))
    g_int = int(clamp(g_int, 0, 255))
    b_int = int(clamp(b_int, 0, 255))
    
    return RGB(
        r=r_int, g=g_int, b=b_int,
        is_visible=True,
        region=SpectrumRegion.VISIBLE
    )


def get_color_name(wavelength_nm: float) -> str:
    wavelength = wavelength_nm
    
    if wavelength < 380.0:
        return "Ultraviolet"
    elif wavelength < 450.0:
        return "Violet"
    elif wavelength < 495.0:
        return "Blue"
    elif wavelength < 570.0:
        return "Green"
    elif wavelength < 590.0:
        return "Yellow"
    elif wavelength < 620.0:
        return "Orange"
    elif wavelength < 780.0:
        return "Red"
    else:
        return "Infrared"


def get_region_description(region: SpectrumRegion) -> str:
    descriptions = {
        SpectrumRegion.ULTRAVIOLET: "Ultraviolet (invisible, high energy)",
        SpectrumRegion.VISIBLE: "Visible spectrum",
        SpectrumRegion.INFRARED: "Infrared (invisible, low energy)",
    }
    return descriptions.get(region, "Unknown")
