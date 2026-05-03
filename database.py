from datetime import datetime
from sqlalchemy import (
    create_engine, 
    Column, 
    Integer, 
    Float, 
    String, 
    DateTime,
    Numeric,
    Boolean,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

SQLALCHEMY_DATABASE_URL = "sqlite:///./quantum_dot.db"

POOL_SIZE = 10
MAX_OVERFLOW = 20
POOL_TIMEOUT = 30
POOL_RECYCLE = 3600

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=QueuePool,
    pool_size=POOL_SIZE,
    max_overflow=MAX_OVERFLOW,
    pool_timeout=POOL_TIMEOUT,
    pool_recycle=POOL_RECYCLE,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False
)

Base = declarative_base()


class QuantumDotCalculation(Base):
    __tablename__ = "quantum_dot_calculations"

    id = Column(Integer, primary_key=True, index=True)
    material = Column(String(10), index=True, nullable=False)
    diameter_nm = Column(Numeric(precision=15, scale=6), nullable=False)
    absorption_wavelength_nm = Column(Numeric(precision=15, scale=6), nullable=False)
    emission_wavelength_nm = Column(Numeric(precision=15, scale=6), nullable=False)
    band_gap_ev = Column(Numeric(precision=15, scale=10), nullable=False)
    confinement_energy_ev = Column(Numeric(precision=15, scale=10), nullable=False)
    coulomb_energy_ev = Column(Numeric(precision=15, scale=10), nullable=False)
    color_r = Column(Integer, nullable=False)
    color_g = Column(Integer, nullable=False)
    color_b = Column(Integer, nullable=False)
    color_hex = Column(String(7), nullable=False)
    color_name = Column(String(20), nullable=False)
    is_visible = Column(Boolean, default=True, nullable=False)
    spectrum_region = Column(String(20), default="visible", nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "material": self.material,
            "diameter_nm": float(self.diameter_nm) if self.diameter_nm else None,
            "absorption_wavelength_nm": float(self.absorption_wavelength_nm) if self.absorption_wavelength_nm else None,
            "emission_wavelength_nm": float(self.emission_wavelength_nm) if self.emission_wavelength_nm else None,
            "band_gap_ev": float(self.band_gap_ev) if self.band_gap_ev else None,
            "confinement_energy_ev": float(self.confinement_energy_ev) if self.confinement_energy_ev else None,
            "coulomb_energy_ev": float(self.coulomb_energy_ev) if self.coulomb_energy_ev else None,
            "color": {
                "r": self.color_r,
                "g": self.color_g,
                "b": self.color_b,
                "hex": self.color_hex,
                "name": self.color_name,
                "is_visible": self.is_visible,
                "region": self.spectrum_region,
            },
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_db_pool_status() -> dict:
    pool = engine.pool
    return {
        "pool_size": pool.size(),
        "checked_in": pool.checkedin(),
        "checked_out": pool.checkedout(),
        "overflow": pool.overflow(),
    }
