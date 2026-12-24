import io
import json
import uuid
from pathlib import Path
from PIL import Image,UnidentifiedImageError
from django.conf import settings
from django.core.files.base import ContentFile
from django.db import connection,DatabaseError,transaction
from django.http import JsonResponse,FileResponse,Http404
from django.shortcuts import get_object_or_404
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET,require_POST
from .models import RadarImage,RecognitionJob
from .jobs import reserve_slot,release_slot,enqueue_job

def csrf_failure(request,reason=''):
    return JsonResponse({'error':'Request verification failed. Refresh the page and try again.'},status=403)

@ensure_csrf_cookie
@require_GET
def health(request):
    try:
        with connection.cursor() as cursor:
            cursor.execute('SELECT 1')
            cursor.fetchone()
    except DatabaseError:
        return JsonResponse({'status':'error','service':'rainfall-backend','database':'unavailable'},status=503)
    return JsonResponse({'status':'ok','service':'rainfall-backend','database':'ok'})

def save_radar(raw,name):
    if not raw or len(raw)>10*1024*1024:
        raise ValueError('Upload a PNG or JPEG radar image no larger than 10 MB.')
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ('PNG','JPEG'):
                raise ValueError('Only PNG and JPEG files are supported.')
            if image.size!=(960,859):
                raise ValueError('Upload a radar image using the original 960x859 map template.')
            if getattr(image,'n_frames',1)!=1:
                raise ValueError('Upload a single-frame image.')
            image.load()
            output=io.BytesIO()
            image.convert('RGB').save(output,format='PNG')
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise ValueError('The image cannot be read or is corrupt.') from exc
    radar=RadarImage(original_name=Path(name).name[:255])
    radar.image.save(f'{radar.id}.png',ContentFile(output.getvalue()),save=True)
    return radar

def radar_response(radar):
    return {'id':str(radar.id),'name':radar.original_name,'width':960,'height':859,
            'url':f'/api/images/{radar.id}/'}

@require_POST
def upload_image(request):
    file=request.FILES.get('image')
    if file is None:
        return JsonResponse({'error':'Select a radar image.'},status=400)
    if file.size>10*1024*1024:
        return JsonResponse({'error':'Images must be no larger than 10 MB.'},status=400)
    try:
        radar=save_radar(file.read(),file.name)
    except ValueError as exc:
        return JsonResponse({'error':str(exc)},status=400)
    return JsonResponse(radar_response(radar),status=201)

@require_POST
def sample_image(request):
    samples=sorted(settings.SYSTEM_DIR.glob('z_rada_*.png'))
    if len(samples)!=1:
        return JsonResponse({'error':'The sample image is unavailable. Upload a radar image.'},status=404)
    radar=save_radar(samples[0].read_bytes(),samples[0].name)
    return JsonResponse(radar_response(radar),status=201)

@require_GET
def image_file(request,image_id):
    radar=get_object_or_404(RadarImage,pk=image_id)
    try:
        return FileResponse(radar.image.open('rb'),content_type='image/png')
    except FileNotFoundError:
        raise Http404

@require_POST
def ask_question(request):
    try:
        data=json.loads(request.body)
    except (ValueError,UnicodeDecodeError):
        return JsonResponse({'error':'The request body must be JSON.'},status=400)
    if not isinstance(data,dict):
        return JsonResponse({'error':'Invalid request format.'},status=400)
    question=data.get('question')
    if not isinstance(question,str) or not 1<=len(question.strip())<=2000:
        return JsonResponse({'error':'Enter a question of 1 to 2,000 characters.'},status=400)
    radar=None
    archive_time=data.get('archive_time','') or ''
    if archive_time:
        from system.radar_archive import RadarArchive
        try:
            RadarArchive().frame(archive_time)
        except (ValueError,OSError):
            return JsonResponse({'error':'The selected radar time is unavailable. Select another time.'},status=400)
        if data.get('image_id'):
            return JsonResponse({'error':'Select either an archive frame or an uploaded image.'},status=400)
    if data.get('image_id'):
        try:
            image_id=uuid.UUID(str(data['image_id']))
        except (ValueError,TypeError):
            return JsonResponse({'error':'Invalid image ID. Upload the image again.'},status=400)
        radar=get_object_or_404(RadarImage,pk=image_id)
    if not reserve_slot():
        return JsonResponse({'error':'The recognition queue is busy. Try again shortly.'},status=429)
    try:
        with transaction.atomic():
            job=RecognitionJob.objects.create(radar=radar,question=question.strip(),archive_time=archive_time)
            transaction.on_commit(lambda:enqueue_job(job.id))
    except Exception:
        release_slot()
        raise
    return JsonResponse({'id':str(job.id),'state':job.state},status=202)

@require_GET
def job_status(request,job_id):
    job=get_object_or_404(RecognitionJob,pk=job_id)
    return JsonResponse({'id':str(job.id),'state':job.state,'result':job.result if job.state=='completed' else None,
                         'error':job.error if job.state=='failed' else None})

@require_GET
def export_report(request,job_id):
    from .report_export import export_docx
    job=get_object_or_404(RecognitionJob,pk=job_id)
    if job.state!='completed':
        return JsonResponse({'error':'Wait for recognition to finish before downloading the report.'},status=409)
    report=job.result.get('report')
    if not report:
        return JsonResponse({'error':'No regional rainfall report is available for this query.'},status=404)
    try:
        document=export_docx(report)
    except (ValueError,KeyError,TypeError):
        return JsonResponse({'error':'The report is incomplete and cannot be exported.'},status=400)
    stamp=(report.get('observation_time') or 'unknown_observation_time').replace(':','').replace('T','_')
    return FileResponse(io.BytesIO(document),as_attachment=True,
        filename=f"{report['region']}_rainfall_report_{stamp}.docx",
        content_type='application/vnd.openxmlformats-officedocument.wordprocessingml.document')

@require_GET
def job_asset(request,job_id,filename):
    if filename not in ('city_only.png','city_mask.png','reflectivity_gray.png','frame_0.png','frame_1.png','frame_2.png'):
        raise Http404
    job=get_object_or_404(RecognitionJob,pk=job_id,state='completed')
    if not job.artifact_directory:
        raise Http404
    directory=(settings.SYSTEM_DIR.parent / job.artifact_directory).resolve()
    allowed_root=(Path(settings.MEDIA_ROOT)/'results'/str(job.id)).resolve()
    if not directory.is_relative_to(allowed_root):
        raise Http404
    try:
        return FileResponse((directory/filename).open('rb'),content_type='image/png')
    except FileNotFoundError:
        raise Http404


@require_GET
def weather_cities(request):
    from .weather import cities
    query=request.GET.get('q','').strip()
    rows=[{k:row[k] for k in ('code','name','province')} for row in cities()
          if not query or query in row['name'] or query in row['province'] or query==row['code']]
    return JsonResponse({'cities':rows})


@require_GET
def weather_forecast(request):
    from .weather import get_forecast
    value=request.GET.get('city','350200').strip()
    if len(value)>60:
        return JsonResponse({'error':'The city name is too long.'},status=400)
    try:
        return JsonResponse(get_forecast(value))
    except ValueError as exc:
        return JsonResponse({'error':str(exc)},status=400)
    except RuntimeError as exc:
        return JsonResponse({'error':str(exc)},status=503)


@require_GET
def radar_catalog(request):
    from system.radar_archive import RadarArchive
    from urllib.parse import urlencode
    try:
        data=RadarArchive().catalog(request.GET.get('date'))
    except (ValueError,OSError) as exc:
        return JsonResponse({'error':str(exc)},status=400)
    for row in data['frames']:
        row['url']='/api/radar/frame/?'+urlencode({'time':row['time']})
    return JsonResponse(data)


@require_GET
def radar_frame(request):
    from system.radar_archive import RadarArchive
    try:
        path=RadarArchive().frame(request.GET.get('time'))
        response=FileResponse(path.open('rb'),content_type='image/png')
        response['Cache-Control']='private, max-age=3600'
        return response
    except (ValueError,OSError):
        raise Http404
