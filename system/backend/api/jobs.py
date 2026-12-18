"""Serial inference queue; status and results persist in SQLite."""
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from django.db import close_old_connections
from django.utils import timezone
from .models import RecognitionJob
from .services import get_runtime

logger=logging.getLogger(__name__)
_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rainfall')
_slots=BoundedSemaphore(8)

def reserve_slot():
    return _slots.acquire(blocking=False)

def release_slot():
    _slots.release()

def enqueue_job(job_id):
    try:
        _executor.submit(run_job,job_id)
    except RuntimeError:
        RecognitionJob.objects.filter(pk=job_id).update(state='failed',error='The service is restarting. Submit the query again shortly.')
        release_slot()

def run_job(job_id):
    close_old_connections()
    try:
        RecognitionJob.objects.filter(pk=job_id).update(state='running',updated_at=timezone.now())
        job=RecognitionJob.objects.select_related('radar').get(pk=job_id)
        result,directory=get_runtime().answer(job)
        RecognitionJob.objects.filter(pk=job_id).update(state='completed',result=result,
            artifact_directory=directory,updated_at=timezone.now())
    except Exception:
        logger.exception('Recognition job failed: %s',job_id)
        RecognitionJob.objects.filter(pk=job_id).update(state='failed',
            error='Recognition failed. Check the backend log and retry.',updated_at=timezone.now())
    finally:
        close_old_connections()
        release_slot()
