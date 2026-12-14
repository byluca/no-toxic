"""Definitions for the objects used by our moderation endpoints."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

TextStr = Annotated[
    str, 
    StringConstraints(strip_whitespace=True, min_length=1)
]

class ModeratePayload(BaseModel):
    text: TextStr = Field(..., description="Comment text to evaluate")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "You are completely wrong and I disagree with your point."
            }
        }
    )