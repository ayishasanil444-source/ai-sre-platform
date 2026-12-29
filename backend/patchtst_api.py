
import numpy as np

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from backend.patchtst_service import get_patchtst_service


router = APIRouter(
    tags=["PatchTST Experimental Detector"]
)


class PatchTSTPredictionRequest(BaseModel):

    machine_id: str = Field(
        ...,
        description="Currently supported machine: machine-1-1"
    )

    features: list[list[float]] = Field(
        ...,
        min_length=65,
        description=(
            "At least 65 observations, each containing "
            "exactly 38 numerical features."
        ),
    )

    @field_validator("machine_id")
    @classmethod
    def validate_machine_id(cls, value):

        if value != "machine-1-1":
            raise ValueError(
                "PatchTST currently supports only machine-1-1."
            )

        return value

    @field_validator("features")
    @classmethod
    def validate_features(cls, values):

        for index, row in enumerate(values):

            if len(row) != 38:
                raise ValueError(
                    f"Observation {index} must contain exactly "
                    "38 features."
                )

            if not all(np.isfinite(value) for value in row):
                raise ValueError(
                    f"Observation {index} contains invalid "
                    "numerical values."
                )

        return values


@router.post("/predict-smd-patchtst")
def predict_smd_patchtst(data: PatchTSTPredictionRequest):

    try:

        service = get_patchtst_service()

        return service.predict(data.features)

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error),
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"PatchTST prediction failed: {error}",
        )
