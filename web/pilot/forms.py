import re
import uuid

from django import forms
from django.core.validators import RegexValidator


class RunForm(forms.Form):
    submission = forms.UUIDField(widget=forms.HiddenInput, initial=uuid.uuid4)
    source = forms.ChoiceField(label="Trajetória", choices=[
        ("demo", "Exemplo sintético do SOZLab"), ("upload", "Meus arquivos GROMACS"),
    ])
    topology = forms.FileField(label="Topologia GRO", required=False, widget=forms.FileInput(attrs={"accept": ".gro"}))
    trajectory = forms.FileField(label="Trajetória XTC", required=False, widget=forms.FileInput(attrs={"accept": ".xtc"}))
    residue = forms.CharField(label="Nome do resíduo do soluto", initial="LIG", max_length=5, required=False,
                              validators=[RegexValidator(re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_+-]{0,4}\Z"),
                                                         "Use o nome de um resíduo presente na topologia.")])
    cutoff = forms.DecimalField(label="Raio da zona (Å)", initial=3.5, min_value=1, max_value=8,
                                max_digits=2, decimal_places=1, localize=False)
    stride = forms.TypedChoiceField(label="Amostragem", coerce=int, choices=[
        (1, "Todos os quadros"), (2, "A cada 2 quadros"), (4, "A cada 4 quadros"), (10, "A cada 10 quadros"),
    ])
    gap = forms.DecimalField(label="Ausência tolerada (ps)", initial=0, min_value=0, max_value=100,
                             max_digits=4, decimal_places=1, localize=False)
    density = forms.BooleanField(label="Incluir mapa de densidade 3D (OpenDX)", required=False)

    def clean(self):
        data = super().clean()
        if data.get("source") == "upload":
            if not data.get("residue"):
                self.add_error("residue", "Indique o resíduo que define o centro da zona.")
            for name, suffix, maximum in [("topology", ".gro", 512 * 1024), ("trajectory", ".xtc", 6 * 1024**2)]:
                item = data.get(name)
                if not item or not item.name.lower().endswith(suffix) or item.size > maximum:
                    self.add_error(name, f"Escolha um arquivo {suffix} de até {maximum // 1024} KiB.")
        return data
