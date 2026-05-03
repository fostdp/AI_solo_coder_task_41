from contextlib import asynccontextmanager
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional, List
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
import io

from database import (
    get_db, 
    init_db, 
    QuantumDotCalculation,
    get_db_pool_status
)
from quantum_dot_calculator import (
    Material,
    calculate_quantum_dot,
)
from wavelength_to_rgb import (
    wavelength_to_rgb, 
    get_color_name,
    SpectrumRegion
)
from spectrum_simulator import (
    generate_single_spectrum,
    generate_combined_spectrum,
    generate_diameter_range,
    batch_spectrum_to_csv,
    GAUSSIAN_FWHM_NM,
    SPECTRUM_POINTS,
)


def parse_material(material_str: str) -> Material:
    upper_str = material_str.upper()
    for mat in Material:
        if mat.value.upper() == upper_str:
            return mat
    raise ValueError(f"Unknown material: {material_str}")


def to_decimal(value: float, precision: int = 10) -> Decimal:
    return Decimal(str(value)).quantize(
        Decimal(f'1.{"0"*precision}'), 
        rounding=ROUND_HALF_UP
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="量子点光谱计算 API",
    description="基于有效质量近似(EMA)的量子点吸收峰/发射峰波长计算API",
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CalculationRequest(BaseModel):
    material: str = Field(
        ...,
        description="量子点材料，可选值: CdSe 或 InP",
        example="CdSe"
    )
    diameter_nm: float = Field(
        ...,
        gt=0.001,
        le=100.0,
        description="量子点粒径（直径，单位：纳米），有效范围 0.001-100 nm，建议范围 2-10 nm",
        example=4.0
    )


class BatchSimulationRequest(BaseModel):
    material: str = Field(
        ...,
        description="量子点材料，可选值: CdSe 或 InP",
        example="CdSe"
    )
    start_diameter_nm: float = Field(
        ...,
        gt=0.5,
        lt=20.0,
        description="起始粒径（直径，单位：纳米），有效范围 0.5-20 nm",
        example=2.0
    )
    end_diameter_nm: float = Field(
        ...,
        gt=0.5,
        lt=20.0,
        description="结束粒径（直径，单位：纳米），有效范围 0.5-20 nm，必须大于起始粒径",
        example=8.0
    )
    step_nm: float = Field(
        ...,
        gt=0.01,
        le=5.0,
        description="粒径步进（单位：纳米），有效范围 0.01-5.0 nm",
        example=0.5
    )
    spectrum_points: int = Field(
        default=SPECTRUM_POINTS,
        ge=50,
        le=500,
        description="每个光谱的数据点数，建议范围 50-500",
        example=200
    )
    fwhm_nm: float = Field(
        default=GAUSSIAN_FWHM_NM,
        gt=5.0,
        le=100.0,
        description="高斯函数半高全宽（FWHM），单位：纳米",
        example=30.0
    )


class SpectrumPointModel(BaseModel):
    wavelength_nm: float
    intensity: float
    diameter_nm: Optional[float] = None


class SingleDiameterSpectrumModel(BaseModel):
    diameter_nm: float
    absorption_peak_nm: float
    emission_peak_nm: float
    absorption_spectrum: List[SpectrumPointModel]
    emission_spectrum: List[SpectrumPointModel]
    color_r: int
    color_g: int
    color_b: int
    color_hex: str
    color_name: str
    is_visible: bool
    spectrum_region: str


class BatchSimulationResponse(BaseModel):
    material: str
    start_diameter_nm: float
    end_diameter_nm: float
    step_nm: float
    total_diameters: int
    generated_at: str
    spectra: List[SingleDiameterSpectrumModel]
    combined_absorption: List[SpectrumPointModel]
    combined_emission: List[SpectrumPointModel]


class ColorInfo(BaseModel):
    r: int
    g: int
    b: int
    hex: str
    name: str
    is_visible: bool
    region: str


class CalculationResponse(BaseModel):
    id: int
    material: str
    diameter_nm: float
    absorption_wavelength_nm: float
    emission_wavelength_nm: float
    band_gap_ev: float
    confinement_energy_ev: float
    coulomb_energy_ev: float
    color: ColorInfo
    created_at: str


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    data: List[CalculationResponse]


class HealthResponse(BaseModel):
    status: str
    version: str
    db_pool: Optional[dict] = None


@app.post("/api/calculate", response_model=CalculationResponse)
def calculate(
    request: CalculationRequest,
    db: Session = Depends(get_db)
):
    try:
        material = parse_material(request.material)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的材料类型: {request.material}。可选值: CdSe, InP"
        )
    
    if request.diameter_nm < 0.001 or request.diameter_nm > 100.0:
        raise HTTPException(
            status_code=400,
            detail="粒径需在 0.001-100 nm 范围内"
        )
    
    if request.diameter_nm < 0.5:
        raise HTTPException(
            status_code=400,
            detail="粒径过小（<0.5nm），量子限制效应模型不再适用"
        )
    
    if request.diameter_nm > 20.0:
        raise HTTPException(
            status_code=400,
            detail="粒径过大（>20nm），已接近体相材料，量子限制效应不明显"
        )
    
    qd_result = calculate_quantum_dot(material, request.diameter_nm)
    
    rgb = wavelength_to_rgb(qd_result.emission_wavelength_nm)
    color_name = get_color_name(qd_result.emission_wavelength_nm)
    
    calc_record = QuantumDotCalculation(
        material=material.value,
        diameter_nm=to_decimal(request.diameter_nm, 6),
        absorption_wavelength_nm=to_decimal(qd_result.absorption_wavelength_nm, 6),
        emission_wavelength_nm=to_decimal(qd_result.emission_wavelength_nm, 6),
        band_gap_ev=to_decimal(qd_result.band_gap_ev, 10),
        confinement_energy_ev=to_decimal(qd_result.confinement_energy_ev, 10),
        coulomb_energy_ev=to_decimal(qd_result.coulomb_energy_ev, 10),
        color_r=rgb.r,
        color_g=rgb.g,
        color_b=rgb.b,
        color_hex=rgb.to_hex(),
        color_name=color_name,
        is_visible=rgb.is_visible,
        spectrum_region=rgb.region.value,
    )
    
    db.add(calc_record)
    try:
        db.commit()
        db.refresh(calc_record)
    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"数据库保存失败: {str(e)}"
        )
    
    return CalculationResponse(
        id=calc_record.id,
        material=calc_record.material,
        diameter_nm=float(calc_record.diameter_nm),
        absorption_wavelength_nm=float(calc_record.absorption_wavelength_nm),
        emission_wavelength_nm=float(calc_record.emission_wavelength_nm),
        band_gap_ev=float(calc_record.band_gap_ev),
        confinement_energy_ev=float(calc_record.confinement_energy_ev),
        coulomb_energy_ev=float(calc_record.coulomb_energy_ev),
        color=ColorInfo(
            r=rgb.r,
            g=rgb.g,
            b=rgb.b,
            hex=rgb.to_hex(),
            name=color_name,
            is_visible=rgb.is_visible,
            region=rgb.region.value,
        ),
        created_at=calc_record.created_at.isoformat(),
    )


@app.post("/api/simulate/batch", response_model=BatchSimulationResponse)
def batch_simulate(
    request: BatchSimulationRequest,
    format: Optional[str] = Query(
        default="json",
        description="输出格式: json 或 csv",
        pattern="^(json|csv)$"
    ),
):
    try:
        material = parse_material(request.material)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的材料类型: {request.material}。可选值: CdSe, InP"
        )
    
    if request.start_diameter_nm >= request.end_diameter_nm:
        raise HTTPException(
            status_code=400,
            detail="结束粒径必须大于起始粒径"
        )
    
    if request.start_diameter_nm < 0.5 or request.end_diameter_nm > 20.0:
        raise HTTPException(
            status_code=400,
            detail="粒径范围需在 0.5-20 nm 内"
        )
    
    diameters = generate_diameter_range(
        request.start_diameter_nm,
        request.end_diameter_nm,
        request.step_nm
    )
    
    if len(diameters) == 0:
        raise HTTPException(
            status_code=400,
            detail="步进过大，无法生成任何粒径点"
        )
    
    if len(diameters) > 500:
        raise HTTPException(
            status_code=400,
            detail=f"生成的粒径点过多（{len(diameters)}个），请增大步进值（最大500个点）"
        )
    
    spectra = []
    absorption_peaks = []
    emission_peaks = []
    
    for diameter in diameters:
        qd_result = calculate_quantum_dot(material, diameter)
        
        rgb = wavelength_to_rgb(qd_result.emission_wavelength_nm)
        color_name = get_color_name(qd_result.emission_wavelength_nm)
        
        absorption_spectrum = generate_single_spectrum(
            peak_wavelength=qd_result.absorption_wavelength_nm,
            fwhm=request.fwhm_nm,
            num_points=request.spectrum_points,
            diameter_nm=diameter,
        )
        
        emission_spectrum = generate_single_spectrum(
            peak_wavelength=qd_result.emission_wavelength_nm,
            fwhm=request.fwhm_nm,
            num_points=request.spectrum_points,
            diameter_nm=diameter,
        )
        
        absorption_peaks.append((qd_result.absorption_wavelength_nm, 1.0))
        emission_peaks.append((qd_result.emission_wavelength_nm, 1.0))
        
        spectra.append(SingleDiameterSpectrumModel(
            diameter_nm=diameter,
            absorption_peak_nm=qd_result.absorption_wavelength_nm,
            emission_peak_nm=qd_result.emission_wavelength_nm,
            absorption_spectrum=[
                SpectrumPointModel(
                    wavelength_nm=p.wavelength_nm,
                    intensity=p.intensity,
                    diameter_nm=p.diameter_nm
                )
                for p in absorption_spectrum
            ],
            emission_spectrum=[
                SpectrumPointModel(
                    wavelength_nm=p.wavelength_nm,
                    intensity=p.intensity,
                    diameter_nm=p.diameter_nm
                )
                for p in emission_spectrum
            ],
            color_r=rgb.r,
            color_g=rgb.g,
            color_b=rgb.b,
            color_hex=rgb.to_hex(),
            color_name=color_name,
            is_visible=rgb.is_visible,
            spectrum_region=rgb.region.value,
        ))
    
    combined_absorption = generate_combined_spectrum(
        peaks=absorption_peaks,
        fwhm=request.fwhm_nm,
        num_points=request.spectrum_points,
    )
    
    combined_emission = generate_combined_spectrum(
        peaks=emission_peaks,
        fwhm=request.fwhm_nm,
        num_points=request.spectrum_points,
    )
    
    generated_at = datetime.utcnow().isoformat()
    
    if format and format.lower() == "csv":
        from spectrum_simulator import BatchSpectrumResult, SingleDiameterSpectrum as InternalSpectrum
        
        internal_spectra = []
        for s in spectra:
            internal_spectra.append(
                InternalSpectrum(
                    diameter_nm=s.diameter_nm,
                    absorption_peak_nm=s.absorption_peak_nm,
                    emission_peak_nm=s.emission_peak_nm,
                    absorption_spectrum=s.absorption_spectrum,
                    emission_spectrum=s.emission_spectrum,
                    color_r=s.color_r,
                    color_g=s.color_g,
                    color_b=s.color_b,
                    color_hex=s.color_hex,
                    color_name=s.color_name,
                    is_visible=s.is_visible,
                    spectrum_region=s.spectrum_region,
                )
            )
        
        batch_result = BatchSpectrumResult(
            material=request.material,
            start_diameter_nm=request.start_diameter_nm,
            end_diameter_nm=request.end_diameter_nm,
            step_nm=request.step_nm,
            total_points=len(spectra),
            generated_at=generated_at,
            spectra=internal_spectra,
            combined_absorption=combined_absorption,
            combined_emission=combined_emission,
        )
        
        csv_content = batch_spectrum_to_csv(batch_result)
        
        stream = io.StringIO(csv_content)
        stream.seek(0)
        
        return StreamingResponse(
            iter([stream.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=quantum_dot_spectrum_{material.value}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
            }
        )
    
    return BatchSimulationResponse(
        material=material.value,
        start_diameter_nm=request.start_diameter_nm,
        end_diameter_nm=request.end_diameter_nm,
        step_nm=request.step_nm,
        total_diameters=len(spectra),
        generated_at=generated_at,
        spectra=spectra,
        combined_absorption=[
            SpectrumPointModel(
                wavelength_nm=p.wavelength_nm,
                intensity=p.intensity
            )
            for p in combined_absorption
        ],
        combined_emission=[
            SpectrumPointModel(
                wavelength_nm=p.wavelength_nm,
                intensity=p.intensity
            )
            for p in combined_emission
        ],
    )


@app.get("/api/history", response_model=HistoryResponse)
def get_history(
    limit: int = Query(default=20, ge=1, le=100, description="每页条数"),
    offset: int = Query(default=0, ge=0, description="偏移量"),
    material: Optional[str] = Query(default=None, description="按材料筛选: CdSe 或 InP"),
    db: Session = Depends(get_db)
):
    query = db.query(QuantumDotCalculation)
    
    if material:
        try:
            mat = parse_material(material)
            query = query.filter(QuantumDotCalculation.material == mat.value)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的材料类型: {material}。可选值: CdSe, InP"
            )
    
    total = query.count()
    
    records = (
        query.order_by(QuantumDotCalculation.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    
    return HistoryResponse(
        total=total,
        limit=limit,
        offset=offset,
        data=[
            CalculationResponse(
                id=r.id,
                material=r.material,
                diameter_nm=float(r.diameter_nm) if r.diameter_nm else 0.0,
                absorption_wavelength_nm=float(r.absorption_wavelength_nm) if r.absorption_wavelength_nm else 0.0,
                emission_wavelength_nm=float(r.emission_wavelength_nm) if r.emission_wavelength_nm else 0.0,
                band_gap_ev=float(r.band_gap_ev) if r.band_gap_ev else 0.0,
                confinement_energy_ev=float(r.confinement_energy_ev) if r.confinement_energy_ev else 0.0,
                coulomb_energy_ev=float(r.coulomb_energy_ev) if r.coulomb_energy_ev else 0.0,
                color=ColorInfo(
                    r=r.color_r,
                    g=r.color_g,
                    b=r.color_b,
                    hex=r.color_hex,
                    name=r.color_name,
                    is_visible=r.is_visible if hasattr(r, 'is_visible') else True,
                    region=r.spectrum_region if hasattr(r, 'spectrum_region') else "visible",
                ),
                created_at=r.created_at.isoformat() if r.created_at else None,
            )
            for r in records
        ],
    )


@app.get("/api/history/{record_id}", response_model=CalculationResponse)
def get_record_by_id(
    record_id: int,
    db: Session = Depends(get_db)
):
    record = db.query(QuantumDotCalculation).filter(
        QuantumDotCalculation.id == record_id
    ).first()
    
    if not record:
        raise HTTPException(
            status_code=404,
            detail=f"未找到ID为 {record_id} 的计算记录"
        )
    
    return CalculationResponse(
        id=record.id,
        material=record.material,
        diameter_nm=float(record.diameter_nm) if record.diameter_nm else 0.0,
        absorption_wavelength_nm=float(record.absorption_wavelength_nm) if record.absorption_wavelength_nm else 0.0,
        emission_wavelength_nm=float(record.emission_wavelength_nm) if record.emission_wavelength_nm else 0.0,
        band_gap_ev=float(record.band_gap_ev) if record.band_gap_ev else 0.0,
        confinement_energy_ev=float(record.confinement_energy_ev) if record.confinement_energy_ev else 0.0,
        coulomb_energy_ev=float(record.coulomb_energy_ev) if record.coulomb_energy_ev else 0.0,
        color=ColorInfo(
            r=record.color_r,
            g=record.color_g,
            b=record.color_b,
            hex=record.color_hex,
            name=record.color_name,
            is_visible=record.is_visible if hasattr(record, 'is_visible') else True,
            region=record.spectrum_region if hasattr(record, 'spectrum_region') else "visible",
        ),
        created_at=record.created_at.isoformat() if record.created_at else None,
    )


@app.get("/api/health", response_model=HealthResponse)
def health_check():
    try:
        db_status = get_db_pool_status()
    except Exception:
        db_status = None
    
    return HealthResponse(
        status="ok",
        version="1.2.0",
        db_pool=db_status
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
