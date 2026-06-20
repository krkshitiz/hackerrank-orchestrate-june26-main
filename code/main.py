from __future__ import annotations

import csv
import logging
import sys
import time
import traceback
from typing import Any

try:
    from code.data_loader import load_and_merge_claims, yield_claim_records
    from code.extraction_engine import EvidenceReviewAgent
    from code.fusion_engine import DecisionFusionEngine
    from code.schemas import ClaimStatus, FinalOutputRow
except ModuleNotFoundError:  # pragma: no cover - supports `python code/main.py`.
    from data_loader import load_and_merge_claims, yield_claim_records
    from extraction_engine import EvidenceReviewAgent
    from fusion_engine import DecisionFusionEngine
    from schemas import ClaimStatus, FinalOutputRow


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)


def process_pipeline() -> None:
    """Run the claim review ETL pipeline and write output.csv."""
    claims_path = "dataset/claims.csv"
    history_path = "dataset/user_history.csv"
    output_path = "output.csv"

    agent = EvidenceReviewAgent()
    fusion_engine = DecisionFusionEngine()

    logging.info("Loading claims from %s and history from %s", claims_path, history_path)
    df = load_and_merge_claims(claims_path, history_path)

    fieldnames = list(FinalOutputRow.model_fields.keys())

    with open(output_path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()

        for record in yield_claim_records(df):
            try:
                logging.info("Processing user_id=%s", record.get("user_id", ""))

                # Enforce Gemini Free Tier Pacing: Max 15 Requests per Minute (1 every 4s)
                logging.info("Waiting 4s before text extraction to respect Gemini Free Tier...")
                time.sleep(4)

                text_claim = agent.extract_text_claim(
                    record["user_claim"],
                    record["claim_object"],
                )

                visual_evidence_list = []
                for image_dict in record["image_paths"]:
                    
                    # Pace each individual image request as well
                    logging.info("Waiting 4s before image inspection to respect Gemini Free Tier...")
                    time.sleep(4)
                    
                    vis_ev = agent.inspect_image(
                        image_dict["path"],
                        record["claim_object"],
                        _string_value(text_claim.claimed_part),
                    )
                    visual_evidence_list.append(vis_ev)

                final_row = fusion_engine.evaluate_claim(
                    record,
                    text_claim,
                    visual_evidence_list,
                )
                writer.writerow(_serialize_output_row(final_row))

            except Exception as exc:
                logging.error(
                    "Error processing user_id=%s: %s",
                    record.get("user_id", ""),
                    exc,
                )
                logging.error(traceback.format_exc())

                fallback_row = FinalOutputRow(
                    user_id=str(record.get("user_id", "")),
                    image_paths=_record_image_paths_as_string(record),
                    user_claim=str(record.get("user_claim", "")),
                    claim_object=str(record.get("claim_object", "")),
                    evidence_standard_met=False,
                    evidence_standard_met_reason=(
                        "Pipeline encountered a processing error or API failure."
                    ),
                    risk_flags="manual_review_required",
                    issue_type="unknown",
                    object_part="unknown",
                    claim_status=ClaimStatus.NOT_ENOUGH_INFORMATION,
                    claim_status_justification=(
                        "Error during processing. Manual review required."
                    ),
                    supporting_image_ids="none",
                    valid_image=False,
                    severity="unknown",
                )
                writer.writerow(_serialize_output_row(fallback_row))

                # Cool down after an error before hitting the API again
                logging.info("Waiting 4 seconds after error to recover API quota...")
                time.sleep(4)

    logging.info("Wrote predictions to %s", output_path)


def _serialize_output_row(row: FinalOutputRow) -> dict[str, Any]:
    dumped = row.model_dump(mode="json")
    return {key: _csv_value(dumped.get(key, "")) for key in FinalOutputRow.model_fields}


def _csv_value(value: Any) -> Any:
    if isinstance(value, bool):
        return str(value).lower()

    return value


def _string_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def _record_image_paths_as_string(record: dict[str, Any]) -> str:
    image_paths = record.get("image_paths", "")

    if isinstance(image_paths, list):
        paths: list[str] = []
        for image_path in image_paths:
            if isinstance(image_path, dict):
                path = image_path.get("path")
            else:
                path = image_path

            if path:
                paths.append(str(path))
        return ";".join(paths)

    return str(image_paths)


if __name__ == "__main__":
    process_pipeline()