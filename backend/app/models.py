"""Pydantic models mirroring job.json (docs/contracts/solver_cli.md) and request bodies."""
from __future__ import annotations

import math
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_EXCITATIONS = 100_000
MAX_RCS_SAMPLES = 20_000_000   # Na * Np * No


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AngleRange(_Strict):
    start: float
    stop: float
    step: float

    @model_validator(mode="after")
    def _check(self) -> "AngleRange":
        for name in ("start", "stop", "step"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} sonlu bir sayı olmalı")
        if self.step == 0 and self.start != self.stop:
            raise ValueError("step sıfır olamaz")
        if self.step != 0 and (self.stop - self.start) * self.step < 0:
            raise ValueError("step işareti start/stop yönüyle uyumsuz")
        return self


AngleSpec = Union[float, list[float], AngleRange]


def _check_angle_spec(v: Any) -> Any:
    if isinstance(v, list):
        if not v:
            raise ValueError("açı listesi boş olamaz")
        if not all(math.isfinite(x) for x in v):
            raise ValueError("açılar sonlu sayılar olmalı")
    elif isinstance(v, float) and not math.isfinite(v):
        raise ValueError("açı sonlu bir sayı olmalı")
    return v


class Formulation(_Strict):
    type: Literal["auto", "EFIE", "MFIE", "CFIE"] = "auto"
    alpha: float = Field(0.5, ge=0.0, le=1.0)


class MlfmaCfg(_Strict):
    digits: int = Field(3, ge=1, le=8)
    leaf_box_wavelengths: float = Field(0.25, gt=0.0, le=2.0)
    near_field_precision: Literal["single", "double"] = "single"


class SolverCfg(_Strict):
    type: Literal["auto", "gmres", "fgmres", "bicgstab", "direct"] = "auto"
    restart: int = Field(50, ge=1, le=10_000)
    tol: float = Field(1e-3, gt=0.0, lt=1.0)
    max_iter: int = Field(1000, ge=1, le=1_000_000)
    preconditioner: Literal["auto", "none", "block_jacobi", "ilu0", "sai"] = "auto"


class ExcitationCfg(_Strict):
    mode: Literal["monostatic", "bistatic"] = "monostatic"
    theta_deg: AngleSpec = Field(default_factory=lambda: AngleRange(start=0.0, stop=180.0, step=1.0))
    phi_deg: AngleSpec = 0.0
    polarizations: list[Literal["theta", "phi"]] = Field(default_factory=lambda: ["theta", "phi"])

    @field_validator("theta_deg", "phi_deg")
    @classmethod
    def _angles(cls, v: Any) -> Any:
        return _check_angle_spec(v)

    @field_validator("polarizations")
    @classmethod
    def _pols(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("en az bir polarizasyon gerekli")
        if len(set(v)) != len(v):
            raise ValueError("polarizasyonlar tekrar edemez")
        return v


class ObservationCfg(_Strict):
    theta_deg: AngleSpec = Field(default_factory=lambda: AngleRange(start=0.0, stop=180.0, step=1.0))
    phi_deg: AngleSpec = 0.0

    @field_validator("theta_deg", "phi_deg")
    @classmethod
    def _angles(cls, v: Any) -> Any:
        return _check_angle_spec(v)


class OutputsCfg(_Strict):
    save_currents: Literal["none", "first", "all"] = "first"
    # false | true (= all) | {"every": k} | [excitation indices]  (docs/contracts/solver_cli.md)
    save_coefficients: Union[bool, dict[str, int], list[int]] = False
    save_rwg: bool = False


class JobConfig(_Strict):
    """job.json without the ``mesh`` section (added by the backend)."""

    frequency_hz: float = Field(3.0e8, gt=0.0, le=1.0e13)
    formulation: Formulation = Field(default_factory=Formulation)
    method: Literal["auto", "mom", "mlfma"] = "auto"
    mlfma: MlfmaCfg = Field(default_factory=MlfmaCfg)
    solver: SolverCfg = Field(default_factory=SolverCfg)
    excitation: ExcitationCfg = Field(default_factory=ExcitationCfg)
    observation: ObservationCfg = Field(default_factory=ObservationCfg)
    outputs: OutputsCfg = Field(default_factory=OutputsCfg)

    @model_validator(mode="before")
    @classmethod
    def _drop_mesh(cls, data: Any) -> Any:
        # The backend injects the mesh section itself; tolerate clients that send one.
        if isinstance(data, dict) and "mesh" in data:
            data = {k: v for k, v in data.items() if k != "mesh"}
        return data

    @model_validator(mode="after")
    def _cross(self) -> "JobConfig":
        if self.solver.type == "direct" and self.method == "mlfma":
            raise ValueError("'direct' çözücü yalnızca method=mom ile kullanılabilir")
        if self.formulation.type == "MFIE" and self.excitation.mode == "bistatic":
            pass  # allowed
        return self

    def to_json_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class JobCreate(_Strict):
    geometry_id: str
    name: Optional[str] = Field(None, max_length=200)
    config: JobConfig = Field(default_factory=JobConfig)
    target: str = Field("local", max_length=32)         # id of GET /api/targets


class MeshSpec(_Strict):
    edge_length_m: Optional[float] = Field(None, gt=0.0)
    frequency_hz: Optional[float] = Field(None, gt=0.0)
    elements_per_wavelength: float = Field(10.0, ge=1.0, le=1000.0)

    @model_validator(mode="after")
    def _one_mode(self) -> "MeshSpec":
        if self.edge_length_m is None and self.frequency_hz is None:
            raise ValueError("mesh için edge_length_m veya frequency_hz verilmeli")
        return self


class GenerateRequest(_Strict):
    shape: str
    params: dict[str, float] = Field(default_factory=dict)
    mesh: MeshSpec
    name: Optional[str] = Field(None, max_length=200)


class RemeshRequest(_Strict):
    """POST /api/geometries/{id}/remesh: new mesh size (edge length or frequency-driven) + optional CAD options."""
    edge_length_m: Optional[float] = Field(None, gt=0.0)
    frequency_hz: Optional[float] = Field(None, gt=0.0)
    elements_per_wavelength: float = Field(10.0, ge=1.0, le=1000.0)
    heal: Optional[bool] = None       # CAD only; default: as in the original import
    reheal: bool = False              # CAD only: ignore the cached healed shape, re-run the healing ladder
    scale: Optional[float] = Field(None, gt=0.0)   # CAD only: new extra scale (default: unchanged)

    @model_validator(mode="after")
    def _one_mode(self) -> "RemeshRequest":
        if self.edge_length_m is None and self.frequency_hz is None:
            raise ValueError("edge_length_m veya frequency_hz verilmeli")
        return self
