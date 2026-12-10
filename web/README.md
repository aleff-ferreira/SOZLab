# SOZLab at AMAZONIA WORKS

Open the [tester workbench](https://sozlab.amazoniaworks.com/sozlab/), create a SOZLab username and password, and submit a run. The SOZLab card on the institutional Projects page opens the same workbench after the site's shared login. An individual SOZLab account owns each submission. The registration form collects a username and a password.

The example is the upstream seeded Langevin system with 900 waters and a 14-atom solute. The upload option takes one GRO topology and its matching XTC trajectory in the same atom order. Set the solute residue name, radius in Å, sampling stride and allowed interruption in ps. A density map requires three non-collinear solute atoms. The engine superposes the solute on the first frame and measures water density on a 20 Å cube with 1 Å voxels.

Results include the occupancy trace, uncertainty on mean occupancy, complete-visit duration, engine trust notes, CSV and a private ZIP. The ZIP contains the inputs, portable project, native tables, report, manifest and optional OpenDX map. From the unzipped directory:

```sh
sozlab-cli verify results
sozlab-cli run --project project.json --output rerun --report
```

## Workstation deployment

The Linux station uses Python 3.12, uv, systemd user services, Git, and Landlock for the native trajectory reader. Install a committed revision from the SOZLab checkout:

```sh
bash web/deploy/install.sh HEAD
```

The installer exports that commit into a private release directory, installs its engine and web dependencies in a release-specific virtual environment, migrates the database and starts both services. It preserves the existing signing key, users and jobs on redeployment. Pass a previous compatible revision to switch services back. Check migration compatibility before switching to older releases. The protected database and environment file in `~/.local/state/amazoniaworks-sozlab/` and `~/.config/amazoniaworks-sozlab/` belong together when backing up the pilot.

The web service listens on `127.0.0.1:19462`. On the Amazonia Works station the existing Cloudflare Tunnel has an ingress entry for `sozlab.amazoniaworks.com` to that port, before its final 404 rule, and a proxied CNAME pointing to the tunnel. The username, session and uploads use HTTPS. The analysis worker communicates with the web process through SQLite. Lingering keeps the user services running after logout.

## Limits and operations

- GRO up to 512 KiB, XTC up to 6 MiB, up to 6,000 atoms and 1,000 input frames. Each run analyzes 2–400 frames and at most 300 solute atoms. Supported water residue names are SOL, WAT, TIP3 and HOH, with one oxygen named OW, O or OH2 per water.
- One active run per account, eight submissions per rolling day, twelve active runs across accounts and 200 retained runs. The CPU worker runs one analysis at a time, with a two-minute wall limit. It retries an interrupted job once.
- Django hashes passwords, protects forms against CSRF, scopes sessions to the product and checks ownership of results and downloads. Native readers run in a child process with bounded CPU, address space and output size. Landlock grants write access to that job's temporary directory and read access to the scientific runtime. The worker's systemd unit restricts socket families to Unix sockets.
- Completed packages contain the submitted inputs. Results expire seven days after submission. Cleanup runs every fifteen minutes while the worker is running. Access is checked against the expiry on every request. Failure drops the queued input blobs.

```sh
systemctl --user status amazoniaworks-sozlab-{web,worker}.service
journalctl --user -u amazoniaworks-sozlab-worker.service -n 30
```

For development, install the project and `web/requirements.txt`, set the three variables from the private environment file, then run `python web/manage.py test pilot`. `web/prepare_demo.py DIRECTORY --plate plate.png` regenerates the example and renders the catalog image from frame 120 of the saved XTC.
