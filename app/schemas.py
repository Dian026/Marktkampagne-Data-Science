from typing import Literal

from pydantic import BaseModel, Field


Education = Literal[
    "Basic",
    "2n Cycle",
    "Graduation",
    "Master",
    "PhD",
]

MaritalStatus = Literal[
    "Married",
    "Together",
    "Single",
    "Divorced",
    "Widow",
    "Alone",
    "Absurd",
    "YOLO",
]


class Customer(BaseModel):
    customer_id: int | None = Field(
        default=None,
        ge=1,
        examples=[5524],
        description="Optionale ID eines bestehenden Kunden in der Datenbank",
    )

    age: int = Field(..., ge=16, le=110, examples=[45])
    education: Education = Field(..., examples=["Graduation"])
    marital_status: MaritalStatus = Field(..., examples=["Married"])

    income: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        examples=[52000],
    )

    kidhome: int = Field(0, ge=0, le=5)
    teenhome: int = Field(0, ge=0, le=5)

    recency: int = Field(
        ...,
        ge=0,
        le=400,
        description="Days since the last purchase",
    )

    num_deals: int = Field(0, ge=0)
    num_web: int = Field(0, ge=0)
    num_catalog: int = Field(0, ge=0)
    num_store: int = Field(0, ge=0)
    web_visits_month: int = Field(0, ge=0)


class CampaignCustomer(Customer):
    Kampagne_1_Akzeptiert: Literal[0, 1]
    Kampagne_2_Akzeptiert: Literal[0, 1]
    Kampagne_3_Akzeptiert: Literal[0, 1]
    Kampagne_4_Akzeptiert: Literal[0, 1]
    Kampagne_5_Akzeptiert: Literal[0, 1]


class ClassificationOut(BaseModel):
    accepts_campaign: bool
    probability: float
    model: str


class ClusterOut(BaseModel):
    cluster: int
    label: str


class SpendingOut(BaseModel):
    predicted_total_spending: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
    )
    currency_unit: str = "monetary units (as in dataset)"
    model: str


class BatchIn(BaseModel):
    customers: list[CampaignCustomer] = Field(
        ...,
        min_length=1,
        max_length=1000,
    )