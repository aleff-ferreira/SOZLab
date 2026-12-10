from django.http import HttpResponse


class PilotBoundary:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.method == "POST":
            raw = request.META.get("CONTENT_LENGTH") or ""
            limit = 7 * 1024**2 if request.path == "/sozlab/" else 16 * 1024
            if not raw.isdecimal() or len(raw) > 12:
                return HttpResponse("Informe o tamanho da requisição.", status=411)
            if int(raw) > limit:
                return HttpResponse("O envio excede o limite do piloto.", status=413)
        response = self.get_response(request)
        response.headers["Cache-Control"] = "private, no-store, no-transform"
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; img-src 'self'; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
        )
        return response
