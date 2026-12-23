"""Shared docking machinery for the "other and emerging approaches" notebooks.

Three notebooks in this folder are docking campaigns that differ only in
how they prune the library: screening at ultra-large scale keeps the top fraction
of a ranked library, focused-library screening scores building blocks before full
molecules, and fragment-based screening docks fragments and grows the best one.
All three need the same two things: a receptor pocket turned into an energy grid,
and a function that docks one SMILES string into it and returns a score.

That plumbing lives here so the notebooks can spend their cells on the pruning
strategy, which is what distinguishes them. The energy function, the grid, the
pose representation and the search itself are *not* reimplemented here: they are
imported from ``pose_search_common.py`` of the optimization part of this
repository, where they are introduced and documented.

Usage from a notebook in a sibling folder::

    import sys
    sys.path.append("..")
    from docking_common import prepare_receptor, dock_smiles, screen_library

Contents
--------
Receptor        ReceptorSite, prepare_receptor, read_ligand_copy
Docking         DockingResult, dock_smiles, screen_library
Re-exported     the names of pose_search_common used by the notebooks
"""

from dataclasses import dataclass, field
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


# --- Importing the pose-search module of the optimization part ----------------
POSE_SEARCH_MODULE = "pose_search_common"
POSE_SEARCH_FOLDER = "optimization-and-meta-heuristic-algorithms"


def _add_pose_search_to_path():
    """Put the folder that holds pose_search_common.py on sys.path."""
    here = Path(__file__).resolve().parent
    candidates = [here, *here.parents[:3]]
    candidates += [parent / POSE_SEARCH_FOLDER for parent in [here, *here.parents[:3]]]
    for folder in candidates:
        if (folder / f"{POSE_SEARCH_MODULE}.py").exists():
            if str(folder) not in sys.path:
                sys.path.append(str(folder))
            return folder
    looked = "\n  ".join(str(folder) for folder in candidates)
    raise ImportError(
        f"Could not find {POSE_SEARCH_MODULE}.py, which holds the energy function, the "
        f"receptor grid and the pose search reused here. Looked in:\n  {looked}\n"
        f"Copy that file next to this one, or keep the repository layout in which it "
        f"sits in the {POSE_SEARCH_FOLDER} folder.")


_add_pose_search_to_path()

from pose_search_common import (  # noqa: E402
    DATA_DIR, SEARCH_MARGIN, InteractionGrid, PoseBuilder, SearchSpace,
    box_around, build_torsion_tree, fetch_pdb_structure, find_rotatable_bonds,
    flexible_pairs, ligand_atom_properties, read_ligand, read_receptor_atoms,
    simulated_annealing)
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem, Descriptors  # noqa: E402

RDLogger.DisableLog("rdApp.*")   # structure problems are reported by the functions below


# --- The receptor pocket ------------------------------------------------------
@dataclass
class ReceptorSite:
    """A docking box: the receptor energy precomputed on a grid, plus its geometry."""

    grid: InteractionGrid
    center: np.ndarray
    size: np.ndarray
    source: str = ""
    n_receptor_atoms: int = 0
    reference_ligand: object = field(default=None, repr=False)

    def search_space(self, n_torsions, margin=SEARCH_MARGIN):
        """Bounds for the pose variables: how far the ligand may travel in the box."""
        half = np.minimum(self.size/2.0, float(margin))
        return SearchSpace(self.center - half, self.center + half, n_torsions)


def read_ligand_copy(pdb_path, residue_name, chain=None, smiles=None):
    """One copy of a co-crystallized ligand, with its bond orders restored.

    ``read_ligand`` of the pose-search module reads every atom of the residue in
    the file, which is what a single-chain entry needs. Entries with several
    protein chains carry one copy of the ligand per chain, and those copies
    together are not a molecule the bond-order template can be assigned to. Pass
    ``chain`` to keep one of them; left out, the first chain found is used.
    """
    lines = [line for line in Path(pdb_path).read_text().splitlines()
             if line.startswith("HETATM") and line[17:20].strip() == residue_name]
    if not lines:
        raise ValueError(f"Residue {residue_name} is not present in {pdb_path}.")
    chains = sorted({line[21] for line in lines})
    if chain is None:
        chain = chains[0]
    elif chain not in chains:
        raise ValueError(f"Residue {residue_name} is not in chain {chain!r} of {pdb_path}. "
                         f"Chains holding it: {', '.join(chains)}.")
    block = "\n".join(line for line in lines if line[21] == chain)
    molecule = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=False)
    if molecule is None:
        raise ValueError(f"Could not parse residue {residue_name}, chain {chain}, "
                         f"from {pdb_path}.")
    template = Chem.MolFromSmiles(smiles) if smiles else None
    if template is None:
        from pose_search_common import fetch_component_smiles
        template = Chem.MolFromSmiles(fetch_component_smiles(residue_name))
    if template is None:
        raise ValueError(f"Invalid SMILES for residue {residue_name}.")
    return AllChem.AssignBondOrdersFromTemplate(template, molecule)


def prepare_receptor(pdb_id, ligand_residue, directory=DATA_DIR, margin=6.0,
                     ligand_smiles=None, spacing=None, ligand_chain=None):
    """Download a PDB entry and build the energy grid around its bound ligand.

    The box is placed around the co-crystallized ligand named by
    ``ligand_residue``, which is the usual way of saying "dock into the pocket
    this ligand occupies". Any other box can be built by calling InteractionGrid
    directly. ``ligand_chain`` selects one copy of the ligand in entries that
    hold several protein chains.
    """
    path = fetch_pdb_structure(pdb_id, directory)
    receptor_xyz, receptor_elements = read_receptor_atoms(path)
    ligand = (read_ligand(path, ligand_residue, smiles=ligand_smiles) if ligand_chain is None
              else read_ligand_copy(path, ligand_residue, chain=ligand_chain,
                                    smiles=ligand_smiles))
    center, size = box_around(ligand.GetConformer().GetPositions(), margin=margin)
    options = {} if spacing is None else {"spacing": spacing}
    grid = InteractionGrid(receptor_xyz, receptor_elements, center, size, **options)
    return ReceptorSite(grid=grid, center=center, size=size, source=f"{pdb_id}:{ligand_residue}",
                        n_receptor_atoms=grid.n_receptor_atoms, reference_ligand=ligand)


# --- Docking one molecule -----------------------------------------------------
@dataclass
class DockingResult:
    """What docking one molecule produced."""

    identifier: str
    smiles: str
    score: float                 # best energy found, in the arbitrary units of the function
    n_heavy_atoms: int
    n_torsions: int
    seconds: float
    error: str = ""
    pose: object = field(default=None, repr=False)   # best pose, as a molecule with coordinates

    @property
    def failed(self):
        return bool(self.error)


def _three_dimensional(smiles, seed):
    """One energy-minimized 3D conformer, which is the starting point of the search."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("SMILES could not be parsed by RDKit.")
    molecule = Chem.AddHs(molecule)
    if AllChem.EmbedMolecule(molecule, randomSeed=int(seed)) != 0:
        if AllChem.EmbedMolecule(molecule, randomSeed=int(seed), useRandomCoords=True) != 0:
            raise ValueError("No 3D conformer could be generated.")
    AllChem.MMFFOptimizeMolecule(molecule, maxIters=200)
    return Chem.RemoveHs(molecule)


def dock_smiles(smiles, site, identifier="", budget=4000, n_restarts=4, seed=0,
                search_margin=SEARCH_MARGIN, return_pose=False):
    """Dock one molecule given as SMILES into a ReceptorSite and return its score.

    The score is the best (most negative) energy found by ``n_restarts``
    independent simulated-annealing runs that share one allowance of ``budget``
    scored poses. Failures are returned, not raised, so that one bad molecule
    does not stop a library screen.

    With ``return_pose``, the result also carries the coordinates of the best
    pose, as a molecule with one conformer. Anything that reads the geometry of
    the predicted complex - the residues a ligand touches, for instance - needs
    that, and the search has it anyway: it is the state of the best run.
    """
    started = time.perf_counter()
    try:
        molecule = _three_dimensional(smiles, seed)
        branches, root = build_torsion_tree(molecule, find_rotatable_bonds(molecule))
        coordinates = molecule.GetConformer().GetPositions()
        builder = PoseBuilder(coordinates - coordinates[root], branches, root)
        _, classes, radii = ligand_atom_properties(molecule)
        from pose_search_common import ScoringFunction
        score = ScoringFunction(site.grid, builder, classes, radii,
                                flexible_pairs(molecule, branches))
        space = site.search_space(len(branches), margin=search_margin)
        runs = simulated_annealing(score, space, budget, np.random.default_rng(seed),
                                   n_runs=int(n_restarts))
        best_run = min(runs, key=lambda run: run.best_energy)
        pose = None
        if return_pose:
            pose = Chem.Mol(molecule)
            conformer = pose.GetConformer()
            for index, position in enumerate(builder(np.atleast_2d(best_run.best_state))[0]):
                conformer.SetAtomPosition(index, position.tolist())
        return DockingResult(identifier or smiles, smiles, float(best_run.best_energy),
                             molecule.GetNumHeavyAtoms(), len(branches),
                             time.perf_counter() - started, "", pose)
    except Exception as error:                      # noqa: BLE001 - reported per molecule
        return DockingResult(identifier or smiles, smiles, float("nan"), 0, 0,
                             time.perf_counter() - started, f"{type(error).__name__}: {error}")


# --- Docking a library --------------------------------------------------------
_WORKER_STATE = {}


def _worker_setup(site, options):
    _WORKER_STATE["site"] = site
    _WORKER_STATE["options"] = options


def _worker_dock(item):
    identifier, smiles = item
    return dock_smiles(smiles, _WORKER_STATE["site"], identifier=identifier,
                       **_WORKER_STATE["options"])


def screen_library(library, site, smiles_column="smiles", id_column=None, budget=4000,
                   n_restarts=4, seed=0, n_workers=1, report_every=250, verbose=True,
                   return_pose=False):
    """Dock every molecule of a library and return one row per molecule.

    ``library`` is a DataFrame with a SMILES column. The returned frame carries
    the input columns plus ``docking_score``, ``n_heavy_atoms``, ``n_torsions``,
    ``docking_seconds`` and ``docking_error``, in the input order. Molecules that
    could not be docked keep a missing score and the reason in ``docking_error``.
    With ``return_pose``, a ``pose`` column holds the best pose of each molecule
    as a molecule with coordinates; drop that column before writing a CSV.
    """
    if smiles_column not in library.columns:
        raise KeyError(f"The library has no column named {smiles_column!r}. "
                       f"Columns found: {list(library.columns)}")
    identifiers = (library[id_column].astype(str) if id_column
                   else library.index.astype(str)).tolist()
    items = list(zip(identifiers, library[smiles_column].astype(str).tolist()))
    options = dict(budget=budget, n_restarts=n_restarts, seed=seed, return_pose=return_pose)

    started = time.perf_counter()
    results = []
    if int(n_workers) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=int(n_workers), initializer=_worker_setup,
                                 initargs=(site, options)) as pool:
            for done, result in enumerate(pool.map(_worker_dock, items, chunksize=8), start=1):
                results.append(result)
                if verbose and report_every and done % report_every == 0:
                    print(f"  {done}/{len(items)} docked, {time.perf_counter() - started:.0f} s")
    else:
        for done, (identifier, smiles) in enumerate(items, start=1):
            results.append(dock_smiles(smiles, site, identifier=identifier, **options))
            if verbose and report_every and done % report_every == 0:
                print(f"  {done}/{len(items)} docked, {time.perf_counter() - started:.0f} s")

    table = library.reset_index(drop=True).copy()
    table["docking_score"] = [result.score for result in results]
    table["n_heavy_atoms"] = [result.n_heavy_atoms for result in results]
    table["n_torsions"] = [result.n_torsions for result in results]
    table["docking_seconds"] = [result.seconds for result in results]
    table["docking_error"] = [result.error for result in results]
    if return_pose:
        table["pose"] = [result.pose for result in results]
    failed = table["docking_error"].astype(bool).sum()
    if verbose:
        elapsed = time.perf_counter() - started
        print(f"Docked {len(table) - failed} of {len(table)} molecules in {elapsed:.0f} s "
              f"({elapsed/max(len(table), 1):.2f} s per molecule, {failed} failures).")
    if failed == len(table):
        raise RuntimeError("Every molecule failed to dock. The first reason was: "
                           f"{table['docking_error'].iloc[0]}")
    return table


# --- Preparing a library ------------------------------------------------------
SUPPORTED_ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H")


def prepare_library(library, smiles_column="smiles", heavy_atom_range=(6, 60),
                    supported_elements=SUPPORTED_ELEMENTS, keep_largest_fragment=True,
                    verbose=True):
    """Clean a library of SMILES so that every molecule can be docked.

    Three things are removed, each for a reason that would otherwise surface as a
    failure or as a meaningless score: salts and counter-ions (the search treats a
    molecule as one connected body), elements the energy function has no radius
    for, and molecules outside the size range the box can hold. Duplicate
    structures are collapsed, keeping the first row.
    """
    table = library.copy()
    if smiles_column not in table.columns:
        raise KeyError(f"The library has no column named {smiles_column!r}. "
                       f"Columns found: {list(table.columns)}")
    allowed = {element.upper() for element in supported_elements}
    counts = {"parsed": 0, "element": 0, "size": 0, "duplicate": 0}

    canonical, heavy, keep = [], [], []
    for smiles in table[smiles_column].astype(str):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            counts["parsed"] += 1
            canonical.append(None), heavy.append(np.nan), keep.append(False)
            continue
        if keep_largest_fragment:
            fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True)
            molecule = max(fragments, key=lambda part: part.GetNumHeavyAtoms())
        elements = {atom.GetSymbol().upper() for atom in molecule.GetAtoms()}
        n_heavy = molecule.GetNumHeavyAtoms()
        canonical.append(Chem.MolToSmiles(molecule))
        heavy.append(n_heavy)
        if not elements <= allowed:
            counts["element"] += 1
            keep.append(False)
        elif not heavy_atom_range[0] <= n_heavy <= heavy_atom_range[1]:
            counts["size"] += 1
            keep.append(False)
        else:
            keep.append(True)

    table[smiles_column] = canonical
    table["n_heavy_atoms"] = heavy
    table = table[np.array(keep)]
    before = len(table)
    table = table.drop_duplicates(subset=smiles_column).reset_index(drop=True)
    counts["duplicate"] = before - len(table)
    if table.empty:
        raise ValueError("No molecule survived preparation. Check the SMILES column and "
                         "the heavy_atom_range.")
    if verbose:
        print(f"{len(library)} molecules in, {len(table)} kept. Removed: "
              f"{counts['parsed']} unparsable, {counts['element']} with unsupported "
              f"elements, {counts['size']} outside {heavy_atom_range} heavy atoms, "
              f"{counts['duplicate']} duplicate structures.")
    return table


def molecular_properties(smiles):
    """Molecular weight and heavy-atom count, used to check size bias in the scores."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return pd.Series({"molecular_weight": np.nan, "heavy_atoms": np.nan})
    return pd.Series({"molecular_weight": Descriptors.MolWt(molecule),
                      "heavy_atoms": molecule.GetNumHeavyAtoms()})
