from django.apps import AppConfig
import os
import sys
import logging

class ApiConfig(AppConfig):
    default_auto_field='django.db.models.BigAutoField'
    name='api'

    def ready(self):
        serving='runserver' in sys.argv and (os.environ.get('RUN_MAIN')=='true' or '--noreload' in sys.argv)
        if serving:
            from django.db import DatabaseError
            from .models import RecognitionJob
            from .services import get_runtime
            try:
                RecognitionJob.objects.filter(state__in=['queued','running']).update(
                    state='failed',error='The service restarted. Submit the query again.')
            except DatabaseError:
                pass
            logging.getLogger(__name__).info('Loading rainfall recognition model...')
            get_runtime()
