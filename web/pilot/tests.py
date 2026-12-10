import uuid
from datetime import timedelta

from django.contrib.auth import get_user_model
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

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
