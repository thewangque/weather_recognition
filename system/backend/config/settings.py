"""Local development settings. Secrets and uploaded files stay outside frontend."""
import os
import sys
from pathlib import Path
from django.core.exceptions import ImproperlyConfigured
from django.core.management.utils import get_random_secret_key

BASE_DIR=Path(__file__).resolve().parent.parent
SYSTEM_DIR=BASE_DIR.parent
if str(SYSTEM_DIR.parent) not in sys.path:
    sys.path.insert(0,str(SYSTEM_DIR.parent))
DEBUG=os.environ.get('DJANGO_DEBUG','1')=='1'
SECRET_KEY=os.environ.get('DJANGO_SECRET_KEY','')
if not SECRET_KEY:
    if not DEBUG:
        raise ImproperlyConfigured('DJANGO_SECRET_KEY is required when DEBUG is disabled.')
    secret_path=SYSTEM_DIR/'.secrets'/'django_secret_key'
    secret_path.parent.mkdir(parents=True,exist_ok=True)
    if not secret_path.exists():
        try:
            with secret_path.open('x',encoding='utf-8') as f:
                f.write(get_random_secret_key())
        except FileExistsError:
            pass
    SECRET_KEY=secret_path.read_text(encoding='utf-8').strip()

ALLOWED_HOSTS=[h.strip() for h in os.environ.get(
    'DJANGO_ALLOWED_HOSTS','127.0.0.1,localhost,[::1]').split(',') if h.strip()]
INSTALLED_APPS=[
    'django.contrib.admin','django.contrib.auth','django.contrib.contenttypes',
    'django.contrib.sessions','django.contrib.messages','django.contrib.staticfiles',
    'rest_framework','api.apps.ApiConfig',
]
MIDDLEWARE=[
    'django.middleware.security.SecurityMiddleware','django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware','django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware','django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]
ROOT_URLCONF='config.urls'
TEMPLATES=[{'BACKEND':'django.template.backends.django.DjangoTemplates','DIRS':[],
            'APP_DIRS':True,'OPTIONS':{'context_processors':[
                'django.template.context_processors.request','django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages']}}]
WSGI_APPLICATION='config.wsgi.application'
ASGI_APPLICATION='config.asgi.application'
DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':BASE_DIR/'db.sqlite3','OPTIONS':{'timeout':20}}}
AUTH_PASSWORD_VALIDATORS=[{'NAME':'django.contrib.auth.password_validation.'+name} for name in (
    'UserAttributeSimilarityValidator','MinimumLengthValidator','CommonPasswordValidator','NumericPasswordValidator')]
LANGUAGE_CODE='en-us'
TIME_ZONE='Asia/Shanghai'
USE_I18N=True
USE_TZ=True
STATIC_URL='static/'
STATIC_ROOT=BASE_DIR/'staticfiles'
MEDIA_ROOT=SYSTEM_DIR/'uploads'
MEDIA_URL='/media/'
DEFAULT_AUTO_FIELD='django.db.models.BigAutoField'
CSRF_FAILURE_VIEW='api.views.csrf_failure'
DATA_UPLOAD_MAX_MEMORY_SIZE=12*1024*1024
RAINFALL_DEVICE=os.environ.get('RAINFALL_DEVICE') or None
RAINFALL_ENABLE_LLM=os.environ.get('RAINFALL_ENABLE_LLM','1')=='1'
CSRF_TRUSTED_ORIGINS=['http://127.0.0.1:5173','http://localhost:5173']
REST_FRAMEWORK={
    'DEFAULT_RENDERER_CLASSES':['rest_framework.renderers.JSONRenderer'],
    'DEFAULT_PARSER_CLASSES':['rest_framework.parsers.JSONParser','rest_framework.parsers.MultiPartParser',
                              'rest_framework.parsers.FormParser'],
}
