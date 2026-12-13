import uuid
from datetime import timedelta

from django.contrib.auth import get_user_model
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from .i18n import COPY, LUSOPHONE_COUNTRIES, resolve_language
from .models import Run


@override_settings(SECURE_SSL_REDIRECT=False)
class MemberFlow(TestCase):
    def setUp(self):
        self.owner = get_user_model().objects.create_user("operator")
        self.other = get_user_model().objects.create_user("observer")
        self.data = {"submission": str(uuid.uuid4()), "source": "demo", "cutoff": "3.5", "stride": 1, "gap": "0"}

    def test_member_required_and_submission_retry(self):
        home = reverse("home")
        self.assertEqual(self.client.post(home, self.data).status_code, 302)
        self.assertFalse(Run.objects.exists())
        self.client.force_login(self.owner)
        first = self.client.post(home, self.data)
        second = self.client.post(home, self.data)
        self.assertEqual(first.url, second.url)
        self.assertEqual(Run.objects.count(), 1)
        self.data["submission"] = str(uuid.uuid4())
        self.assertEqual(self.client.post(home, self.data).status_code, 409)

    def test_private_results_and_expiry(self):
        run = Run.objects.create(owner=self.owner, submission=uuid.uuid4(), parameters={}, status="done",
                                 archive=b"sample", result={"series": [[0, 0, 2, 0, 0]]})
        links = [reverse("detail", args=[run.pk]), reverse("download", args=[run.pk, "zip"]),
                 reverse("download", args=[run.pk, "csv"])]
        self.client.force_login(self.other)
        self.assertEqual([self.client.get(url).status_code for url in links], [404, 404, 404])
        self.client.force_login(self.owner)
        self.assertEqual(self.client.get(links[1]).content, b"sample")
        Run.objects.filter(pk=run.pk).update(created=timezone.now()-timedelta(days=8))
        self.assertEqual([self.client.get(url).status_code for url in links], [404, 404, 404])

    def test_upload_validation_and_csrf(self):
        self.client.force_login(self.owner)
        response = self.client.post(reverse("home"), {**self.data, "source": "upload", "residue": "LIG"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("trajectory", response.context["form"].errors)
        self.assertEqual(self.client.post(reverse("home"), {**self.data, "cutoff": "0"}).status_code, 400)
        secure_client = Client(enforce_csrf_checks=True)
        secure_client.force_login(self.owner)
        self.assertEqual(secure_client.post(reverse("home"), self.data).status_code, 403)
        self.assertFalse(Run.objects.exists())


@override_settings(SECURE_SSL_REDIRECT=False)
class LocalizationTests(TestCase):
    def setUp(self):
        self.owner = get_user_model().objects.create_user("localiser")

    def test_copy_key_parity_and_no_portuguese_flag(self):
        self.assertEqual(set(COPY["pt-BR"].keys()), set(COPY["en-GB"].keys()))
        for lang, entries in COPY.items():
            for key, value in entries.items():
                self.assertTrue(value.strip(), f"Empty {lang} key: {key}")
                self.assertNotIn("🇵🇹", value)

    def test_geo_and_browser_fallback_resolution(self):
        for cc in LUSOPHONE_COUNTRIES:
            self.assertEqual(resolve_language(country=cc, accept_language="en-GB,en;q=0.9"), "pt-BR")
        for cc in ("GB", "US", "DE", "JP", "FR"):
            self.assertEqual(resolve_language(country=cc, accept_language="pt-BR,pt;q=0.9"), "en-GB")
        self.assertEqual(resolve_language(country="XX", accept_language="pt-PT,pt;q=0.9,en;q=0.5"), "pt-BR")
        self.assertEqual(resolve_language(country="T1", accept_language="en-US,en;q=0.8,pt;q=0.4"), "en-GB")
        self.assertEqual(resolve_language(country="", accept_language="fr-FR,fr;q=0.9"), "en-GB")
        self.assertEqual(resolve_language(explicit="en-GB", country="BR", accept_language="pt-BR"), "en-GB")
        self.assertEqual(resolve_language(explicit="pt-BR", country="GB", accept_language="en-GB"), "pt-BR")

    def test_first_visit_geo_detection_and_switcher_labels(self):
        resp_pt = self.client.get(reverse("login"), HTTP_CF_IPCOUNTRY="PT", HTTP_ACCEPT_LANGUAGE="en-GB")
        self.assertEqual(resp_pt.status_code, 200)
        html_pt = resp_pt.content.decode()
        self.assertIn('<html lang="pt-BR">', html_pt)
        self.assertIn("A água ao redor", html_pt)
        self.assertIn("🇧🇷</span> Português (Brasil)", html_pt)
        self.assertIn("🇬🇧</span> English (UK)", html_pt)
        self.assertNotIn("🇵🇹", html_pt)
        self.assertIn("Accept-Language", resp_pt.headers.get("Vary", ""))
        self.assertIn("Cookie", resp_pt.headers.get("Vary", ""))

        resp_gb = self.client.get(reverse("login"), HTTP_CF_IPCOUNTRY="GB", HTTP_ACCEPT_LANGUAGE="pt-BR")
        html_gb = resp_gb.content.decode()
        self.assertIn('<html lang="en-GB">', html_gb)
        self.assertIn("Water around", html_gb)
        self.assertIn("Sign in to SOZLab", html_gb)
        self.assertNotIn("Entrar no SOZLab", html_gb)
        self.assertNotIn("🇵🇹", html_gb)

    def test_explicit_switch_overrides_geo_persists_and_keeps_deep_link(self):
        run = Run.objects.create(
            owner=self.owner,
            submission=uuid.uuid4(),
            parameters={"source": "demo", "residue": "LIG", "cutoff": 3.5, "stride": 1, "gap": 0.0, "density": True},
            status="done",
            result={"frames": 200, "mean": 12.34, "se": 0.12, "occupied_percent": 99.5,
                    "complete_visit": 1.45, "trust": [], "series": [[0, 0.0, 12, 0, 0]]},
        )
        detail_url = reverse("detail", args=[run.pk])
        self.client.force_login(self.owner)
        switch_resp = self.client.post(
            reverse("set_language"),
            {"lang": "en-GB", "next": detail_url + "?lang=pt-BR"},
            HTTP_CF_IPCOUNTRY="BR",
        )
        self.assertEqual(switch_resp.status_code, 302)
        self.assertEqual(switch_resp.url, detail_url)
        self.assertEqual(self.client.cookies["aw_lang"].value, "en-GB")

        # Subsequent request from Brazil still honours explicit en-GB cookie on detail & home
        detail_resp = self.client.get(detail_url, HTTP_CF_IPCOUNTRY="BR", HTTP_ACCEPT_LANGUAGE="pt-BR")
        detail_html = detail_resp.content.decode()
        self.assertIn('<html lang="en-GB">', detail_html)
        self.assertIn("Mean occupancy", detail_html)
        self.assertIn("Download ZIP archive", detail_html)
        self.assertNotIn("Ocupação média", detail_html)

        home_resp = self.client.get(reverse("home"), HTTP_CF_IPCOUNTRY="BR", HTTP_ACCEPT_LANGUAGE="pt-BR")
        home_html = home_resp.content.decode()
        self.assertIn('<html lang="en-GB">', home_html)
        self.assertIn("Solvation workbench", home_html)
        self.assertIn("Solute residue name", home_html)

        # Open-redirect protection on next parameter
        evil_resp = self.client.post(reverse("set_language"), {"lang": "pt-BR", "next": "https://evil.example/phish"})
        self.assertEqual(evil_resp.status_code, 302)
        self.assertEqual(evil_resp.url, "/sozlab/")

    def test_failed_run_error_translated_in_en_gb(self):
        run = Run.objects.create(
            owner=self.owner,
            submission=uuid.uuid4(),
            parameters={"source": "upload", "residue": "LIG", "cutoff": 3.5, "stride": 1, "gap": 0.0, "density": False},
            status="failed",
            error="O GRO deve conter de 1 a 6.000 átomos.",
        )
        self.client.force_login(self.owner)
        resp = self.client.get(reverse("detail", args=[run.pk]), HTTP_CF_IPCOUNTRY="GB")
        html = resp.content.decode()
        self.assertIn("Analysis failed", html)
        self.assertIn("The GRO file must contain between 1 and 6,000 atoms.", html)

        run_big = Run.objects.create(
            owner=self.owner,
            submission=uuid.uuid4(),
            parameters={"source": "upload", "residue": "LIG", "cutoff": 3.5, "stride": 1, "gap": 0.0, "density": False},
            status="failed",
            error="O pacote excedeu 20 MiB. Reduza a trajetória ou aumente a amostragem.",
        )
        resp_big = self.client.get(reverse("detail", args=[run_big.pk]), HTTP_CF_IPCOUNTRY="GB")
        self.assertIn(
            "The archive exceeded 20 MiB. Shorten the trajectory or increase the sampling stride.",
            resp_big.content.decode(),
        )

    def test_underscore_tags_regional_query_and_stale_aw_country_ignored_on_xx(self):
        self.assertEqual(resolve_language(explicit="pt-PT", country="GB"), "pt-BR")
        self.assertEqual(resolve_language(explicit="en-US", country="BR"), "en-GB")
        self.assertEqual(resolve_language(country="XX", accept_language="pt_BR,en;q=0.5"), "pt-BR")

        # Stale aw_country=BR cookie must not override an explicit unknown edge country (XX)
        self.client.cookies["aw_country"] = "BR"
        resp = self.client.get(
            reverse("login"),
            HTTP_CF_IPCOUNTRY="XX",
            HTTP_ACCEPT_LANGUAGE="en-GB,en;q=0.9",
        )
        html = resp.content.decode()
        self.assertIn('<html lang="en-GB">', html)
        self.assertIn("Water around", html)
        self.assertIn("meta name=\"description\"", html)

