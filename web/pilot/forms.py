import re
import uuid

from django import forms
from django.core.validators import RegexValidator

from .i18n import get_copy

_RESIDUE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_+-]{0,4}\Z")


class RunForm(forms.Form):
    submission = forms.UUIDField(widget=forms.HiddenInput, initial=uuid.uuid4)
    source = forms.ChoiceField(label="Trajetória", choices=[
        ("demo", "Exemplo sintético do SOZLab"), ("upload", "Meus arquivos GROMACS"),
    ])
    topology = forms.FileField(label="Topologia GRO", required=False, widget=forms.FileInput(attrs={"accept": ".gro"}))
    trajectory = forms.FileField(label="Trajetória XTC", required=False, widget=forms.FileInput(attrs={"accept": ".xtc"}))
    residue = forms.CharField(label="Nome do resíduo do soluto", initial="LIG", max_length=5, required=False)
    cutoff = forms.DecimalField(label="Raio da zona (Å)", initial=3.5, min_value=1, max_value=8,
                                max_digits=2, decimal_places=1, localize=False)
    stride = forms.TypedChoiceField(label="Amostragem", coerce=int, choices=[
        (1, "Todos os quadros"), (2, "A cada 2 quadros"), (4, "A cada 4 quadros"), (10, "A cada 10 quadros"),
    ])
    gap = forms.DecimalField(label="Ausência tolerada (ps)", initial=0, min_value=0, max_value=100,
                             max_digits=4, decimal_places=1, localize=False)
    density = forms.BooleanField(label="Incluir mapa de densidade 3D (OpenDX)", required=False)

    def __init__(self, *args, lang="pt-BR", **kwargs):
        super().__init__(*args, **kwargs)
        self.aw_lang = lang
        copy = get_copy(lang)
        self.fields["source"].label = copy["form_source_label"]
        self.fields["source"].choices = [
            ("demo", copy["form_source_demo"]),
            ("upload", copy["form_source_upload"]),
        ]
        self.fields["topology"].label = copy["form_topology_label"]
        self.fields["trajectory"].label = copy["form_trajectory_label"]
        self.fields["residue"].label = copy["form_residue_label"]
        self.fields["residue"].validators = [RegexValidator(_RESIDUE_RE, copy["form_residue_invalid"])]
        self.fields["cutoff"].label = copy["form_cutoff_label"]
        self.fields["stride"].label = copy["form_stride_label"]
        self.fields["stride"].choices = [
            (1, copy["form_stride_1"]),
            (2, copy["form_stride_2"]),
            (4, copy["form_stride_4"]),
            (10, copy["form_stride_10"]),
        ]
        self.fields["gap"].label = copy["form_gap_label"]
        self.fields["density"].label = copy["form_density_label"]

    def clean(self):
        data = super().clean()
        copy = get_copy(self.aw_lang)
        if data.get("source") == "upload":
            if not data.get("residue"):
                self.add_error("residue", copy["form_residue_missing"])
            for name, suffix, maximum in [("topology", ".gro", 512 * 1024), ("trajectory", ".xtc", 6 * 1024**2)]:
                item = data.get(name)
                if not item or not item.name.lower().endswith(suffix) or item.size > maximum:
                    self.add_error(name, copy["form_file_error"].format(suffix=suffix, max_kib=maximum // 1024))
        return data
