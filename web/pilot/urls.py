from django.shortcuts import redirect
from django.urls import path

from . import views

urlpatterns = [
    path("", lambda request: redirect("home")),
    path("sozlab/", views.home, name="home"),
    path("sozlab/entrar/", views.access, name="login"),
    path("sozlab/cadastro/", views.access, {"register": True}, name="register"),
    path("sozlab/sair/", views.sign_out, name="logout"),
    path("sozlab/idioma/", views.set_language, name="set_language"),
    path("sozlab/analises/<uuid:pk>/", views.detail, name="detail"),
    path("sozlab/analises/<uuid:pk>/baixar/<str:kind>/", views.download, name="download"),
]
