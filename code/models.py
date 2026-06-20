from __future__ import annotations

from enum import Enum
from typing import ClassVar, List, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFORMATION = "not_enough_information"


class IssueType(str, Enum):
    DENT = "dent"
    SCRATCH = "scratch"
    CRACK = "crack"
    GLASS_SHATTER = "glass_shatter"
    BROKEN_PART = "broken_part"
    MISSING_PART = "missing_part"
    TORN_PACKAGING = "torn_packaging"
    CRUSHED_PACKAGING = "crushed_packaging"
    WATER_DAMAGE = "water_damage"
    STAIN = "stain"
    NONE = "none"
    UNKNOWN = "unknown"


class CarPart(str, Enum):
    FRONT_BUMPER = "front_bumper"
    REAR_BUMPER = "rear_bumper"
    DOOR = "door"
    HOOD = "hood"
    WINDSHIELD = "windshield"
    SIDE_MIRROR = "side_mirror"
    HEADLIGHT = "headlight"
    TAILLIGHT = "taillight"
    FENDER = "fender"
    QUARTER_PANEL = "quarter_panel"
    BODY = "body"
    UNKNOWN = "unknown"


class LaptopPart(str, Enum):
    SCREEN = "screen"
    KEYBOARD = "keyboard"
    TRACKPAD = "trackpad"
    HINGE = "hinge"
    LID = "lid"
    CORNER = "corner"
    PORT = "port"
    BASE = "base"
    BODY = "body"
    UNKNOWN = "unknown"


class PackagePart(str, Enum):
    BOX = "box"
    PACKAGE_CORNER = "package_corner"
    PACKAGE_SIDE = "package_side"
    SEAL = "seal"
    LABEL = "label"
    CONTENTS = "contents"
    ITEM = "item"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


ClaimObject = Literal["car", "laptop", "package"]
ObjectPart = Union[CarPart, LaptopPart, PackagePart]

_PART_ENUM_BY_OBJECT: dict[str, type[CarPart] | type[LaptopPart] | type[PackagePart]] = {
    "car": CarPart,
    "laptop": LaptopPart,
    "package": PackagePart,
}


def _enum_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    return value


def _coerce_part_for_object(
    *,
    object_value: object,
    part_value: object,
) -> ObjectPart:
    object_key = _enum_value(object_value)
    part_key = _enum_value(part_value)

    if not isinstance(object_key, str) or object_key not in _PART_ENUM_BY_OBJECT:
        return part_value  # type: ignore[return-value]

    enum_type = _PART_ENUM_BY_OBJECT[object_key]
    return enum_type(part_key)


class TextClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claimed_object: ClaimObject
    claimed_part: ObjectPart
    claimed_issue: IssueType

    @model_validator(mode="before")
    @classmethod
    def validate_claimed_part_matches_object(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data

        if "claimed_object" not in data or "claimed_part" not in data:
            return data

        updated = dict(data)
        updated["claimed_part"] = _coerce_part_for_object(
            object_value=updated["claimed_object"],
            part_value=updated["claimed_part"],
        )
        return updated


class VisualEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid_image: bool
    visible_issue: IssueType
    visible_part: ObjectPart
    severity: Severity
    risk_flags: List[str] = Field(default_factory=list)
    image_id: str


class FinalOutputRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    image_paths: str
    user_claim: str
    claim_object: ClaimObject
    evidence_standard_met: bool
    evidence_standard_met_reason: str
    risk_flags: str
    issue_type: IssueType
    object_part: ObjectPart
    claim_status: ClaimStatus
    claim_status_justification: str
    supporting_image_ids: str
    valid_image: bool
    severity: Severity

    OUTPUT_COLUMNS: ClassVar[tuple[str, ...]] = (
        "user_id",
        "image_paths",
        "user_claim",
        "claim_object",
        "evidence_standard_met",
        "evidence_standard_met_reason",
        "risk_flags",
        "issue_type",
        "object_part",
        "claim_status",
        "claim_status_justification",
        "supporting_image_ids",
        "valid_image",
        "severity",
    )

    @model_validator(mode="before")
    @classmethod
    def validate_object_part_matches_claim_object(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data

        if "claim_object" not in data or "object_part" not in data:
            return data

        updated = dict(data)
        updated["object_part"] = _coerce_part_for_object(
            object_value=updated["claim_object"],
            part_value=updated["object_part"],
        )
        return updated

    @field_validator("risk_flags", "supporting_image_ids", mode="before")
    @classmethod
    def serialize_semicolon_list(cls, value: object) -> object:
        if value is None or value == "":
            return "none"

        if isinstance(value, list):
            items = [str(item) for item in value if str(item)]
            return ";".join(items) if items else "none"

        return value

    def to_csv_row(self) -> dict[str, str]:
        row: dict[str, str] = {}
        for column in self.OUTPUT_COLUMNS:
            value = getattr(self, column)
            if isinstance(value, bool):
                row[column] = str(value).lower()
            elif isinstance(value, Enum):
                row[column] = value.value
            else:
                row[column] = str(value)
        return row
