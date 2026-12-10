"""One bounded SOZLab analysis. The worker launches this in an empty, private job directory."""
import json
import os
import resource
import struct
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


class InputError(ValueError):
    """A message that can be shown to the participant."""


def restrict_files():
    """Confine all native readers to this run before importing the scientific stack."""
    from py_landlock import AccessFs, Landlock

    rules = Landlock()
    rules.allow_read(Path(__file__).resolve().parents[1] / "src", sys.prefix, "/usr/lib",
                     "/usr/share/fonts", "/usr/share/zoneinfo", "/etc/fonts")
    rules.add_path_rule("/etc/ld.so.cache", "/dev/urandom", access=AccessFs.READ_FILE)
    rules.add_path_rule("/dev/null", access=AccessFs.READ_FILE | AccessFs.WRITE_FILE)
    rules.allow_read_write(Path.cwd()).apply()


def calculate():
    import MDAnalysis as mda
    import numpy as np
    from engine.analysis import SOZAnalysisEngine, write_project_json
    from engine.export import export_results, verify_export
    from engine.models import (AnalysisOptions, DensityMapConfig, InputConfig, OutputConfig, ProbeConfig,
                               ProjectConfig, SOZDefinition, SOZNode, SelectionSpec, SolventConfig)
    from engine.provenance import write_json_atomic

    params = json.loads(Path("parameters.json").read_text())
    gro, xtc = Path("inputs/system.gro"), Path("inputs/system.xtc")
    with gro.open("rb") as top, xtc.open("rb") as traj:
        top.readline(2048)
        count = top.readline(24).strip()
        header = traj.read(8)
    if not count.isdigit() or not 1 <= int(count) <= 6000:
        raise InputError("O GRO deve conter de 1 a 6.000 átomos.")
    if len(header) != 8 or struct.unpack(">ii", header) != (1995, int(count)):
        raise InputError("O cabeçalho XTC deve corresponder à contagem de átomos do GRO.")
    u = mda.Universe(str(gro), str(xtc))
    total = len(u.trajectory)
    stride = params["stride"]
    if total > 1000 or not 2 <= len(range(0, total, stride)) <= 400:
        raise InputError("Use até 1.000 quadros e uma amostragem que analise de 2 a 400 quadros.")
    residue = params["residue"]
    water_names = ["SOL", "WAT", "TIP3", "HOH"]
    if residue in water_names or not 1 <= np.count_nonzero(u.atoms.resnames == residue) <= 300:
        raise InputError("Escolha um resíduo de soluto que selecione de 1 a 300 átomos no GRO.")
    water = "resname SOL WAT TIP3 HOH and name OW O OH2"
    oxygens = u.select_atoms(water)
    if not len(oxygens) or len(oxygens) != len(oxygens.residues):
        raise InputError("Cada água precisa de um oxigênio OW, O ou OH2 em SOL, WAT, TIP3 ou HOH.")
    if len(oxygens) != len(u.select_atoms("resname SOL WAT TIP3 HOH").residues):
        raise InputError("Alguns resíduos de água não têm um oxigênio reconhecido.")
    previous_time = None
    selection = u.atoms[u.atoms.resnames == residue]
    for frame in range(0, total, stride):
        ts = u.trajectory[frame]
        if (not np.isfinite(ts.positions).all() or not np.isfinite(ts.time) or ts.dimensions is None or
                not np.isfinite(ts.dimensions).all() or float(ts.volume) <= 0):
            raise InputError("Os quadros precisam de coordenadas, tempo e caixa periódica válidos.")
        if previous_time is not None and ts.time <= previous_time:
            raise InputError("Os tempos dos quadros analisados precisam crescer ao longo da trajetória.")
        previous_time = ts.time
        if params["density"] and np.linalg.matrix_rank(selection.positions - selection.positions[0], tol=1e-4) < 2:
            raise InputError("O mapa precisa de três átomos de soluto não colineares. Execute sem o mapa ou altere o resíduo.")
    u.trajectory.close()
    solute = "resname " + residue
    density = []
    if params["density"]:
        density.append(DensityMapConfig(name="water", species_selection=water, align=True, align_selection=solute,
                                        region_selection=solute, grid_size=[20., 20., 20.], grid_spacing=1.))
    cfg = ProjectConfig(
        inputs=InputConfig(topology=str(gro), trajectory=str(xtc)),
        solvent=SolventConfig(water_resnames=water_names, probe=ProbeConfig(selection=water, position="atom")),
        selections={"solute": SelectionSpec(label="solute", selection=solute)},
        sozs=[SOZDefinition(name="shell", description="Water oxygen within the selected radius of any solute atom",
                            root=SOZNode(type="distance", params={"selection_label": "solute",
                                                                 "cutoff": params["cutoff"], "unit": "A"}))],
        analysis=AnalysisOptions(workers=1, store_min_distances=False, stride=stride, gap_tolerance_time=params["gap"]),
        outputs=OutputConfig(output_dir="results"), density_maps=density,
    )
    write_project_json(cfg, "project.json")
    result = SOZAnalysisEngine(cfg).run(use_cache=False)
    result.provenance["environment"]["git_commit"] = os.environ.get("SOZLAB_REVISION")
    result.provenance["working_directory"] = "."
    # The downloaded project runs from the root of the unzipped package.
    for key, relative in (("topology", gro), ("trajectory", xtc)):
        result.provenance["inputs"][key]["path"] = str(relative)
    if params["density"] and "water" not in result.density_results:
        raise InputError("A geometria não permite alinhar o mapa. Execute sem o mapa de densidade.")
    export_results(result, cfg, include_report=True, command_line="sozlab-cli run --project project.json --report")
    if verify_export("results"):
        raise RuntimeError("Export verification failed")
    zone = result.soz_results["shell"]
    fields = ["frame", "time", "n_solvent", "entries", "exits"]
    summary = zone.summary
    record = {
        "frames": summary["n_frames"], "atoms": int(count), "waters": len(oxygens),
        "mean": summary["mean_n_solvent"], "se": summary["uncertainty"]["mean_n_solvent"]["se"],
        "occupied_percent": 100 * summary["occupancy_fraction"],
        "complete_visit": summary["residence"]["continuous"]["mean_visit_duration_complete"],
        "intermittent_visits": summary["residence"]["intermittent"]["n_visits"],
        "timing": summary["timing"], "trust": result.qc_summary["trust"],
        "series": list(zone.per_frame[fields].itertuples(index=False, name=None)), "run_id": result.provenance["run_id"],
    }
    write_json_atomic("view.json", record)
    members = [gro, xtc, Path("project.json")] + sorted(f for f in Path("results").rglob("*") if f.is_file())
    if sum(f.stat().st_size for f in members) > 80 * 1024**2:
        raise InputError("O resultado excedeu o limite do piloto. Aumente o intervalo de amostragem.")
    with ZipFile("result.zip", "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for f in members:
            archive.write(f, f.as_posix())
    if Path("result.zip").stat().st_size > 20 * 1024**2:
        raise InputError("O pacote excedeu 20 MiB. Reduza a trajetória ou aumente a amostragem.")


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (100, 105))
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (80 * 1024**2, 80 * 1024**2))
    try:
        restrict_files()
        calculate()
    except InputError as exc:
        Path("error.txt").write_text(str(exc))
        sys.exit(2)
    except Exception as exc:
        print(f"Analysis failed ({type(exc).__name__})", file=sys.stderr)
        sys.exit(1)
