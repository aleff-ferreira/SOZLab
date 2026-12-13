import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
STATE = Path(os.environ["SOZLAB_STATE"]).resolve()
DEMO = Path(os.environ["SOZLAB_DEMO"]).resolve()
SECRET_KEY = os.environ["SOZLAB_KEY"]
DEBUG = False
ALLOWED_HOSTS = ["sozlab.amazoniaworks.com", "127.0.0.1", "localhost"]
ROOT_URLCONF = "pilot.urls"
INSTALLED_APPS = ["django.contrib.auth", "django.contrib.contenttypes", "django.contrib.sessions", "pilot"]
MIDDLEWARE = [
    "pilot.middleware.PilotBoundary",
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates",
    "DIRS": [BASE / "templates"],
    "OPTIONS": {"context_processors": [
        "django.template.context_processors.request", "django.contrib.auth.context_processors.auth",
        "pilot.i18n.i18n_context",
    ]},
}]
STATIC_ROOT = BASE / "static"
STATIC_URL = "/sozlab/static/"
DATABASES = {"default": {
    "ENGINE": "django.db.backends.sqlite3", "NAME": STATE / "pilot.sqlite3",
    "OPTIONS": {"timeout": 15, "transaction_mode": "IMMEDIATE"},
}}
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator", "OPTIONS": {"min_length": 12}},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
]
LOGIN_URL = "/sozlab/entrar/"
LANGUAGE_CODE = "pt-br"
USE_I18N = True
TIME_ZONE = "America/Porto_Velho"
USE_TZ = True
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
DATA_UPLOAD_MAX_MEMORY_SIZE = 16 * 1024
DATA_UPLOAD_MAX_NUMBER_FIELDS = 12
DATA_UPLOAD_MAX_NUMBER_FILES = 2
FILE_UPLOAD_MAX_MEMORY_SIZE = 256 * 1024
SESSION_COOKIE_NAME = "sozlab_session"
CSRF_COOKIE_NAME = "sozlab_csrf"
SESSION_COOKIE_PATH = CSRF_COOKIE_PATH = "/sozlab/"
SESSION_COOKIE_SECURE = CSRF_COOKIE_SECURE = True
SESSION_COOKIE_HTTPONLY = CSRF_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = CSRF_COOKIE_SAMESITE = "Lax"
SESSION_COOKIE_AGE = 7 * 86400
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SECURE_SSL_REDIRECT = True
SECURE_HSTS_SECONDS = 31536000
SECURE_REFERRER_POLICY = "same-origin"
