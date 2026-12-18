from django.urls import path
from . import views

urlpatterns=[
    path('radar/catalog/',views.radar_catalog,name='radar-catalog'),
    path('radar/frame/',views.radar_frame,name='radar-frame'),
    path('weather/cities/',views.weather_cities,name='weather-cities'),
    path('weather/forecast/',views.weather_forecast,name='weather-forecast'),
    path('health/',views.health,name='health'),
    path('images/',views.upload_image,name='upload-image'),
    path('images/sample/',views.sample_image,name='sample-image'),
    path('images/<uuid:image_id>/',views.image_file,name='image-file'),
    path('questions/',views.ask_question,name='ask-question'),
    path('jobs/<uuid:job_id>/',views.job_status,name='job-status'),
    path('jobs/<uuid:job_id>/report.docx',views.export_report,name='export-report'),
    path('jobs/<uuid:job_id>/assets/<str:filename>',views.job_asset,name='job-asset'),
]
