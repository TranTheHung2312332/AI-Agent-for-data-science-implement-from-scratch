"""Reusable schema types with identical validation across domains."""

from datetime import UTC, datetime
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, Field


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


Timestamp = Annotated[AwareDatetime, AfterValidator(_as_utc)]
NonBlankText = Annotated[str, AfterValidator(_nonblank)]
Sha256 = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]+$")]
NonNegativeInt = Annotated[int, Field(ge=0, strict=True)]
