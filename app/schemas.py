"""
app/schemas.py
Pydantic models for request validation and response shaping.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional


class TriageRequest(BaseModel):
    age: float = Field(..., ge=10, le=80, description="Age in years")
    systolic_bp: float = Field(..., ge=60, le=200, description="Systolic BP mmHg")
    diastolic_bp: float = Field(..., ge=40, le=140, description="Diastolic BP mmHg")
    bs: float = Field(..., ge=4.0, le=25.0, description="Blood sugar mmol/L")
    body_temp: float = Field(..., ge=95.0, le=106.0, description="Body temp °F")
    heart_rate: float = Field(..., ge=40, le=120, description="Heart rate bpm")
    village: Optional[str] = Field(default="", max_length=100)
    asha_id: Optional[str] = Field(default="", max_length=50)
    notes: Optional[str] = Field(default="", max_length=500)

    @field_validator("systolic_bp")
    @classmethod
    def sbp_gt_dbp(cls, v, info):
        # Can't validate cross-field easily here; done in route
        return v


class TriageResponse(BaseModel):
    id: int
    risk_level: str
    confidence: float
    color: str
    action: str
    urgency: int
    flags: list[str]
    probabilities: dict
    contributions: list = []
    explanation: str = ""


class RecordOut(BaseModel):
    id: int
    village: str
    asha_id: str
    age: float
    systolic_bp: float
    diastolic_bp: float
    bs: float
    body_temp: float
    heart_rate: float
    risk_level: str
    confidence: float
    urgency: int
    flags: list[str]
    action: str
    flagged: bool
    notes: str
    created_at: str


class DashboardStats(BaseModel):
    total: int
    high_risk: int
    mid_risk: int
    low_risk: int
    flagged: int
    recent: list[RecordOut]


class FeatureContribution(BaseModel):
    feature: str
    label: str
    contribution: float
    direction: str
    raw: float
