"""Concurrent batch processing and async background job endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, status

from ..dependencies import (
    ProcessOptions,
    get_job_manager,
    get_service,
    read_multiple_upload_bytes,
)
from ..jobs import JobManager
from ..schemas import (
    BatchProcessResponse,
    DetectionModelName,
    JobDetailResponse,
    JobSubmitResponse,
)
from ..service import IDValidatorService

router = APIRouter(prefix="/api/v1", tags=["Batch & Async Jobs"])


@router.post(
    "/batch/process",
    response_model=BatchProcessResponse,
    summary="Process multiple ID images concurrently and return all results",
)
async def batch_process(
    items: list[tuple[str, bytes]] = Depends(read_multiple_upload_bytes),
    model_name: DetectionModelName | None = Query(default=None),
    options: ProcessOptions = Depends(),
    service: IDValidatorService = Depends(get_service),
) -> BatchProcessResponse:
    results = await service.process_batch(
        items,
        model_name=model_name.value if model_name else None,
        conf_threshold=options.conf_threshold,
        preprocess=options.preprocess,
        validate_fields=options.validate_fields,
        include_boxes=options.include_boxes,
        include_annotated_image=options.include_annotated_image,
    )
    succeeded = sum(1 for item in results if item["status"] == "success")
    return BatchProcessResponse(
        total=len(results),
        succeeded=succeeded,
        failed=len(results) - succeeded,
        items=results,
    )


@router.post(
    "/jobs/process",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit one or more ID images for non-blocking background ASGI processing",
)
async def submit_process_job(
    request: Request,
    items: list[tuple[str, bytes]] = Depends(read_multiple_upload_bytes),
    model_name: DetectionModelName | None = Query(default=None),
    options: ProcessOptions = Depends(),
    job_manager: JobManager = Depends(get_job_manager),
) -> JobSubmitResponse:
    record = job_manager.submit_process_job(
        items,
        model_name=model_name.value if model_name else None,
        conf_threshold=options.conf_threshold,
        preprocess=options.preprocess,
        validate_fields=options.validate_fields,
        include_boxes=options.include_boxes,
        include_annotated_image=options.include_annotated_image,
    )
    status_url = str(request.url_for("get_job_status", job_id=record.job_id))
    return JobSubmitResponse(
        job_id=record.job_id,
        status=record.status.value,
        total_items=record.total_items,
        status_url=status_url,
    )


@router.get(
    "/jobs",
    response_model=list[JobDetailResponse],
    summary="List tracked async background jobs",
)
async def list_jobs(job_manager: JobManager = Depends(get_job_manager)) -> list[JobDetailResponse]:
    return [JobDetailResponse(**rec.to_dict()) for rec in job_manager.list_jobs()]


@router.get(
    "/jobs/{job_id}",
    response_model=JobDetailResponse,
    name="get_job_status",
    summary="Poll async background job status and results",
)
async def get_job_status(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> JobDetailResponse:
    return JobDetailResponse(**job_manager.get_job(job_id).to_dict())


@router.delete(
    "/jobs/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete or cancel an async job record",
)
async def delete_job(
    job_id: str,
    job_manager: JobManager = Depends(get_job_manager),
) -> None:
    job_manager.delete_job(job_id)
