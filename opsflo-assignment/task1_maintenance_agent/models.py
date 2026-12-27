"""Validated output schema: only the allowed categories and priorities pass."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["Electrical", "Mechanical", "Sensor", "Unknown"]
Priority = Literal["Low", "Medium", "High"]


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Category
    priority: Priority
    reason: str = Field(min_length=1)


class Record(Classification):
    complaint: str = Field(min_length=3)
    method: Literal["llm", "rules"]
