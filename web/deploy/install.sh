#!/usr/bin/env bash
# Install a named Git revision on the Linux workstation. Keep accounts and inputs outside releases.
set -euo pipefail
umask 077
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
revision=$(git -C "$repo" rev-parse --verify "${1:-HEAD}^{commit}")
runtime="$HOME/.local/share/amazoniaworks-sozlab"
config="$HOME/.config/amazoniaworks-sozlab"
state="$HOME/.local/state/amazoniaworks-sozlab"
release="$runtime/releases/$revision"
units="$HOME/.config/systemd/user"
mkdir -p "$release" "$config" "$state" "$units"
exec 9>"$runtime/install.lock"
flock 9
if [[ ! -f "$release/.ready" ]]; then
  git -C "$repo" archive "$revision" | tar -x -C "$release"
  uv venv --allow-existing "$release/venv" --python python3.12
  uv pip install --python "$release/venv/bin/python" "$release" -r "$release/web/requirements.txt"
  touch "$release/.ready"
fi
python3 - "$config/pilot.env" "$state" "$runtime/demo" <<'PY'
import secrets
import sys
from pathlib import Path
path, state, demo = sys.argv[1:]
if not Path(path).exists():
    with open(path, "x") as f:
        print("SOZLAB_KEY=" + secrets.token_urlsafe(48), file=f)
        print("SOZLAB_STATE=" + state, file=f)
        print("SOZLAB_DEMO=" + demo, file=f)
PY
set -a
. "$config/pilot.env"
set +a
if [[ ! -s "$SOZLAB_DEMO/demo.gro" || ! -s "$SOZLAB_DEMO/demo.xtc" ]]; then
  staging=$(mktemp -d "$runtime/demo-prep.XXXXXX")
  OPENBLAS_NUM_THREADS=1 "$release/venv/bin/python" "$release/web/prepare_demo.py" "$staging"
  mkdir -p "$SOZLAB_DEMO"
  mv "$staging/demo.gro" "$staging/demo.xtc" "$SOZLAB_DEMO/"
  rmdir "$staging"
fi
"$release/venv/bin/python" "$release/web/manage.py" migrate --noinput
for template in "$release"/web/deploy/*.service.in; do
  target="$units/$(basename "$template" .in)"
  sed -e "s|@CHECKOUT@|$release|g" -e "s|@REVISION@|$revision|g" "$template" > "$target.new"
  mv "$target.new" "$target"
done
systemctl --user daemon-reload
systemctl --user enable amazoniaworks-sozlab-{web,worker}.service
systemctl --user restart amazoniaworks-sozlab-{web,worker}.service
systemctl --user is-active amazoniaworks-sozlab-{web,worker}.service
