from __future__ import annotations

from enum import Enum
from typing import Any, Iterable

try:
    from code.schemas import ClaimStatus, FinalOutputRow, TextClaim, VisualEvidence
except ImportError:  # pragma: no cover - supports running from inside code/.
    from schemas import ClaimStatus, FinalOutputRow, TextClaim, VisualEvidence


INSUFFICIENT_RISK_FLAGS = {
    "blurry_image",
    "low_light_or_glare",
    "cropped_or_obstructed",
    "damage_not_visible",
}
CONTRADICTING_RISK_FLAGS = {"wrong_object"}
SEVERITY_RANK = {
    "none": 0,
    "unknown": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
}
RELATED_DAMAGE_TYPES = {
    "crack": {"glass_shatter", "broken_part"},
    "glass_shatter": {"crack", "broken_part"},
    "broken_part": {"crack", "glass_shatter", "missing_part"},
    "missing_part": {"broken_part"},
    "dent": {"crushed_packaging"},
    "crushed_packaging": {"dent", "torn_packaging"},
    "torn_packaging": {"crushed_packaging", "broken_part"},
    "scratch": {"stain"},
    "stain": {"scratch", "water_damage"},
    "water_damage": {"stain"},
}


class DecisionFusionEngine:
    """Fuse extracted text claims and image evidence into final CSV rows."""

    def evaluate_claim(
        self,
        raw_record: dict[str, Any],
        text_claim: TextClaim,
        visual_evidence_list: list[VisualEvidence],
    ) -> FinalOutputRow:
        """Apply deterministic evidence rules and return one final output row."""
        merged_risk_flags = self._aggregate_risk_flags(raw_record, visual_evidence_list)

        supported_images: list[VisualEvidence] = []
        contradicted_images: list[VisualEvidence] = []

        for evidence in visual_evidence_list:
            classification = self._classify_image(evidence, text_claim)
            if classification == "supported":
                supported_images.append(evidence)
            elif classification == "contradicted":
                contradicted_images.append(evidence)

        if supported_images:
            strongest_evidence = max(supported_images, key=self._severity_score)
            return FinalOutputRow(
                user_id=str(raw_record.get("user_id", "")),
                image_paths=self._raw_image_paths(raw_record),
                user_claim=str(raw_record.get("user_claim", "")),
                claim_object=str(raw_record.get("claim_object", text_claim.claimed_object)),
                evidence_standard_met=True,
                evidence_standard_met_reason=(
                    "At least one clear image shows the claimed part and damage."
                ),
                risk_flags=merged_risk_flags,
                issue_type=strongest_evidence.visible_issue,
                object_part=strongest_evidence.visible_part,
                claim_status=ClaimStatus.SUPPORTED,
                claim_status_justification=(
                    "Clear visual evidence supports the claimed damage."
                ),
                supporting_image_ids=self._join_image_ids(supported_images),
                valid_image=True,
                severity=strongest_evidence.severity,
            )

        if contradicted_images:
            contradiction_evidence = max(contradicted_images, key=self._severity_score)
            return FinalOutputRow(
                user_id=str(raw_record.get("user_id", "")),
                image_paths=self._raw_image_paths(raw_record),
                user_claim=str(raw_record.get("user_claim", "")),
                claim_object=str(raw_record.get("claim_object", text_claim.claimed_object)),
                evidence_standard_met=True,
                evidence_standard_met_reason=(
                    "At least one clear image contradicts the claimed damage."
                ),
                risk_flags=merged_risk_flags,
                issue_type=contradiction_evidence.visible_issue,
                object_part=text_claim.claimed_part,
                claim_status=ClaimStatus.CONTRADICTED,
                claim_status_justification=(
                    "Clear visual evidence contradicts the claimed damage."
                ),
                supporting_image_ids=self._join_image_ids(contradicted_images),
                valid_image=True,
                severity=contradiction_evidence.severity,
            )

        return FinalOutputRow(
            user_id=str(raw_record.get("user_id", "")),
            image_paths=self._raw_image_paths(raw_record),
            user_claim=str(raw_record.get("user_claim", "")),
            claim_object=str(raw_record.get("claim_object", text_claim.claimed_object)),
            evidence_standard_met=False,
            evidence_standard_met_reason=(
                "Provided images lack sufficient quality or do not clearly show the "
                "claimed object/part."
            ),
            risk_flags=merged_risk_flags,
            issue_type=text_claim.claimed_issue,
            object_part=text_claim.claimed_part,
            claim_status=ClaimStatus.NOT_ENOUGH_INFORMATION,
            claim_status_justification=(
                "Provided images lack sufficient quality or do not clearly show the "
                "claimed object/part."
            ),
            supporting_image_ids="none",
            valid_image=False,
            severity="unknown",
        )

    def _classify_image(
        self,
        evidence: VisualEvidence,
        text_claim: TextClaim,
    ) -> str:
        risk_flags = self._split_flags(evidence.risk_flags)

        if not evidence.valid_image or risk_flags.intersection(INSUFFICIENT_RISK_FLAGS):
            return "insufficient"

        visible_issue = self._value(evidence.visible_issue)
        if visible_issue == "none" or risk_flags.intersection(CONTRADICTING_RISK_FLAGS):
            return "contradicted"

        if (
            self._value(evidence.visible_part) == self._value(text_claim.claimed_part)
            and self._damage_types_match(
                visible_issue,
                self._value(text_claim.claimed_issue),
            )
        ):
            return "supported"

        return "insufficient"

    def _aggregate_risk_flags(
        self,
        raw_record: dict[str, Any],
        visual_evidence_list: list[VisualEvidence],
    ) -> str:
        ordered_flags: list[str] = []
        seen: set[str] = set()

        def add_flags(values: Iterable[Any]) -> None:
            for raw_value in values:
                flag = str(raw_value).strip()
                if not flag or flag == "none" or flag in seen:
                    continue
                seen.add(flag)
                ordered_flags.append(flag)

        add_flags(self._split_flags(raw_record.get("history_flags", "none")))

        for evidence in visual_evidence_list:
            add_flags(self._split_flags(evidence.risk_flags))

        return ";".join(ordered_flags) if ordered_flags else "none"

    def _damage_types_match(self, visible_issue: str, claimed_issue: str) -> bool:
        if visible_issue == claimed_issue:
            return True

        return visible_issue in RELATED_DAMAGE_TYPES.get(claimed_issue, set())

    def _join_image_ids(self, evidence_list: list[VisualEvidence]) -> str:
        image_ids = [evidence.image_id for evidence in evidence_list if evidence.image_id]
        return ";".join(image_ids) if image_ids else "none"

    def _severity_score(self, evidence: VisualEvidence) -> int:
        return SEVERITY_RANK.get(self._value(evidence.severity), 0)

    def _raw_image_paths(self, raw_record: dict[str, Any]) -> str:
        image_paths = raw_record.get("image_paths", "")

        if isinstance(image_paths, list):
            paths = []
            for image_path in image_paths:
                if isinstance(image_path, dict):
                    path = image_path.get("path")
                else:
                    path = image_path

                if path:
                    paths.append(str(path))
            return ";".join(paths)

        return str(image_paths)

    def _split_flags(self, flags: Any) -> set[str]:
        if flags is None:
            return set()

        if isinstance(flags, str):
            raw_flags = flags.split(";")
        elif isinstance(flags, Iterable):
            raw_flags = flags
        else:
            raw_flags = [flags]

        return {
            str(flag).strip()
            for flag in raw_flags
            if str(flag).strip()
        }

    def _value(self, value: Any) -> str:
        if isinstance(value, Enum):
            return str(value.value)

        return str(value)
