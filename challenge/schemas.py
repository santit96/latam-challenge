from pydantic import BaseModel, Field, field_validator

from challenge.constants import VALID_TIPOVUELO


class FlightData(BaseModel):
    """Schema for a single flight data."""

    OPERA: str = Field(..., description="Airline operator name")
    TIPOVUELO: str = Field(..., description="Flight type: 'N' (National) or 'I' (International)")
    MES: int = Field(..., ge=1, le=12, description="Month number (1-12)")

    @field_validator("TIPOVUELO")
    @classmethod
    def validate_flight_type(cls, v: str) -> str:
        if v not in VALID_TIPOVUELO:
            raise ValueError("TIPOVUELO must be either 'N' (National) or 'I' (International)")
        return v


class PredictRequest(BaseModel):
    """Schema for prediction request."""

    flights: list[FlightData] = Field(..., min_length=1, description="List of flights to predict")


class PredictResponse(BaseModel):
    """Schema for prediction response."""

    predict: list[int] = Field(..., description="List of delay predictions (0 or 1)")
