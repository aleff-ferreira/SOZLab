import csv
import time
from datetime import timedelta

from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.db import transaction
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.utils.crypto import salted_hmac
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_http_methods, require_POST, require_safe

from .forms import RunForm
from .models import Attempts, Run


def admit_auth(request, register):
    peer = request.META.get("HTTP_CF_CONNECTING_IP") or request.META.get("REMOTE_ADDR", "local")
    window, maximum = (3600, 5) if register else (900, 20)
    now = int(time.time())
    key = salted_hmac("sozlab-access", f"{register}/{peer}").hexdigest()
    with transaction.atomic():
        entry, _ = Attempts.objects.get_or_create(key=key, defaults={"started": now})
        if now - entry.started >= window:
            entry.started, entry.count = now, 0
        if entry.count >= maximum:
            return False
        entry.count += 1
        entry.save()
    return True


@require_http_methods(["GET", "HEAD", "POST"])
def access(request, register=False):
    if request.user.is_authenticated:
        return redirect("home")
    data = request.POST if request.method == "POST" else None
    form = UserCreationForm(data) if register else AuthenticationForm(request, data=data)
    status = 200
    if data is not None:
        if not admit_auth(request, register):
            return render(request, "limit.html", status=429)
        if form.is_valid():
            user = form.save() if register else form.get_user()
            login(request, user)
            target = request.GET.get("next", "")
            if target.startswith("/sozlab/") and url_has_allowed_host_and_scheme(target, {request.get_host()}):
                return redirect(target)
            return redirect("home")
        status = 400
    return render(request, "access.html", {"form": form, "register": register}, status=status)


@require_POST
def sign_out(request):
    logout(request)
    return redirect("login")


def owned(request):
    return Run.objects.filter(owner=request.user, created__gte=timezone.now() - timedelta(days=7))


@login_required
@require_http_methods(["GET", "HEAD", "POST"])
def home(request):
    form = RunForm(request.POST, request.FILES) if request.method == "POST" else RunForm()
    status = 200
    if request.method == "POST" and form.is_valid():
        data = form.cleaned_data
        demo = data["source"] == "demo"
        params = {"source": data["source"], "residue": "LIG" if demo else data["residue"],
                  "cutoff": float(data["cutoff"]), "stride": data["stride"],
                  "gap": float(data["gap"]), "density": data["density"]}
        with transaction.atomic():
            previous = owned(request).filter(submission=data["submission"]).only("id").first()
            if previous:
                return redirect("detail", pk=previous.pk)
            active = Run.objects.filter(status__in=["queued", "running"])
            if active.filter(owner=request.user).exists():
                form.add_error(None, "Aguarde a conclusão da sua análise em andamento.")
                status = 409
            elif (active.count() >= 12 or Run.objects.filter(created__gte=timezone.now()-timedelta(days=7)).count() >= 200
                  or owned(request).filter(created__gte=timezone.now()-timedelta(days=1)).count() >= 8):
                form.add_error(None, "O limite de análises do piloto foi atingido. Tente novamente mais tarde.")
                status = 429
            else:
                run = Run.objects.create(owner=request.user, submission=data["submission"], parameters=params,
                                         topology=b"" if demo else data["topology"].read(),
                                         trajectory=b"" if demo else data["trajectory"].read())
                return redirect("detail", pk=run.pk)
    elif request.method == "POST":
        status = 400
    history = owned(request).only("id", "created", "parameters", "status").order_by("-created")
    return render(request, "home.html", {"form": form, "history": history}, status=status)


@login_required
@require_safe
def detail(request, pk):
    run = get_object_or_404(owned(request).defer("archive", "topology", "trajectory"), pk=pk)
    return render(request, "detail.html", {"run": run})


@login_required
@require_safe
def download(request, pk, kind):
    if kind not in {"zip", "csv"}:
        raise Http404
    run = get_object_or_404(owned(request).only("archive" if kind == "zip" else "result"), pk=pk, status="done")
    if kind == "zip":
        response = HttpResponse(run.archive, content_type="application/zip")
    else:
        response = HttpResponse(content_type="text/csv; charset=utf-8")
        writer = csv.writer(response)
        writer.writerow(["frame", "time_ps", "n_solvent", "entries", "exits"])
        writer.writerows(run.result["series"])
    response.headers["Content-Disposition"] = f'attachment; filename="sozlab-{pk}.{kind}"'
    return response
