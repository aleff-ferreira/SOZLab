import uuid

from django.conf import settings
from django.db import models


class Run(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    submission = models.UUIDField()
    created = models.DateTimeField(auto_now_add=True, db_index=True)
    status = models.CharField(max_length=8, default="queued", db_index=True)
    attempts = models.PositiveSmallIntegerField(default=0)
    parameters = models.JSONField()
    topology = models.BinaryField(default=bytes)
    trajectory = models.BinaryField(default=bytes)
    result = models.JSONField(default=dict)
    archive = models.BinaryField(default=bytes)
    error = models.CharField(max_length=350, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["owner", "submission"], name="unique_sozlab_submission")]


class Attempts(models.Model):
    key = models.CharField(max_length=64, primary_key=True)
    started = models.PositiveBigIntegerField()
    count = models.PositiveIntegerField(default=0)
