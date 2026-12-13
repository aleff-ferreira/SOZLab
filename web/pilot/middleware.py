from django.http import HttpResponse
from django.utils import translation
from django.utils.cache import patch_vary_headers

from .i18n import (
    django_lang_code,
    get_copy,
    normalize_lang,
    resolve_request_language,
    set_language_cookie,
)


class PilotBoundary:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        lang = resolve_request_language(request)
        request.aw_lang = lang
        copy = get_copy(lang)
        if request.method == "POST":
            raw = request.META.get("CONTENT_LENGTH") or ""
            limit = 7 * 1024**2 if request.path == "/sozlab/" else 16 * 1024
            if not raw.isdecimal() or len(raw) > 12:
                return HttpResponse(copy["err_411"], status=411)
            if int(raw) > limit:
                return HttpResponse(copy["err_413"], status=413)
        translation.activate(django_lang_code(lang))
        try:
            response = self.get_response(request)
        finally:
            translation.deactivate()
        if request.method in ("GET", "HEAD") and normalize_lang(request.GET.get("lang")):
            set_language_cookie(response, request, lang)
        patch_vary_headers(response, ("Accept-Language", "Cookie"))
        response.headers["Cache-Control"] = "private, no-store, no-transform"
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; img-src 'self'; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
        )
        return response
