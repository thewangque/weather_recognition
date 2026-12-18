from django.db import migrations,models

class Migration(migrations.Migration):
    dependencies=[('api','0001_initial')]
    operations=[migrations.AddField(model_name='recognitionjob',name='archive_time',
                                   field=models.CharField(blank=True,default='',max_length=19))]
