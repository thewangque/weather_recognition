import uuid
from django.db import models

class RadarImage(models.Model):
    id=models.UUIDField(primary_key=True,default=uuid.uuid4,editable=False)
    image=models.FileField(upload_to='radar/')
    original_name=models.CharField(max_length=255)
    created_at=models.DateTimeField(auto_now_add=True)

class RecognitionJob(models.Model):
    id=models.UUIDField(primary_key=True,default=uuid.uuid4,editable=False)
    radar=models.ForeignKey(RadarImage,null=True,blank=True,on_delete=models.SET_NULL)
    question=models.CharField(max_length=2000)
    archive_time=models.CharField(max_length=19,blank=True,default='')
    state=models.CharField(max_length=20,default='queued')
    result=models.JSONField(default=dict)
    error=models.CharField(max_length=500,blank=True)
    artifact_directory=models.TextField(blank=True)
    created_at=models.DateTimeField(auto_now_add=True)
    updated_at=models.DateTimeField(auto_now=True)
