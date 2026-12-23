"""Shared pose-search machinery for the optimization and meta-heuristic notebooks.

The pose-search notebooks of this repository all need the same four things: a
simplified energy function, a precomputed receptor grid, a pose representation
over translation, orientation and torsion angles, and a genetic algorithm to
compare against.

So that "the same" is literal rather than a copy, the code is kept here and
imported, instead of being duplicated in each notebook. Every definition below
is the one introduced and explained in `genetic_algorithms/genetic_algorithms.ipynb`;
that notebook remains the place where the energy function, the grid and the three
search strategies are documented, and nothing here changes its behaviour.

Usage from a notebook in a sibling folder::

    import sys
    sys.path.append("..")
    from pose_search_common import (InteractionGrid, ScoringFunction, SearchSpace,
                                    Budget, prepare_receptor_and_ligand, ...)

Contents
--------
Structure input      fetch_pdb_structure, fetch_component_smiles, read_receptor_atoms,
                     read_ligand, ligand_atom_properties
Energy               classify_atoms, repulsion, pair_energy, InteractionGrid, box_around
Pose representation  find_rotatable_bonds, build_torsion_tree, PoseBuilder,
                     quaternion_matrices, normalize_quaternions
Scoring              flexible_pairs, ScoringFunction
Search bookkeeping   SearchSpace, Budget, SearchResult, BudgetExhausted, variable_scale
Search methods       random_move, simulated_annealing, solis_wets, evolve,
                     genetic_algorithm, lamarckian_genetic_algorithm, compare_methods
Reporting            pose_rmsd, results_table, summarize, convergence_frame,
                     plot_convergence
"""

# --- Imports --------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
import json
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

RDLogger.DisableLog("rdApp.*")  # structure problems are reported by the functions below


# --- Shared defaults ------------------------------------------------------
# Defaults shared by every pose-search notebook. Values that belong to one worked
# example (PDB entry, ligand residue, evaluation budget, seed) stay in the
# notebook that uses them.
DATA_DIR = Path("data")

GRID_SPACING = 0.375          # angstroms between grid points
BOX_MARGIN = 6.0              # angstroms added around the ligand to define the box
SEARCH_MARGIN = 4.0           # how far the ligand reference atom may travel
INTERACTION_CUTOFF = 8.0      # angstroms, beyond which a receptor atom is ignored
OUTSIDE_PENALTY = 100.0       # per ligand atom pushed out of the box
RMSD_THRESHOLD = 2.0          # angstroms, the usual criterion for a reproduced pose


# --- Reading a receptor and a ligand --------------------------------------
def fetch_pdb_structure(pdb_id, directory=DATA_DIR):
    """Download one PDB entry from RCSB and return the local file path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{pdb_id.lower()}.pdb"
    if not path.exists():
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
        try:
            urllib.request.urlretrieve(url, path)
        except OSError as error:
            raise RuntimeError(f"Could not download PDB entry {pdb_id} from {url}: {error}")
    return path


def fetch_component_smiles(residue_name):
    """Canonical SMILES of a PDB chemical component, used to assign bond orders."""
    url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{residue_name.upper()}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            record = json.load(response)
    except OSError as error:
        raise RuntimeError(f"Could not read the definition of residue {residue_name}: {error}")
    for entry in record.get("pdbx_chem_comp_descriptor", []):
        if entry.get("type") == "SMILES_CANONICAL":
            return entry["descriptor"]
    raise ValueError(f"No canonical SMILES found for residue {residue_name}.")


def read_receptor_atoms(pdb_path, exclude_residues=("HOH",)):
    """Protein heavy atoms: coordinates and element symbols."""
    coordinates, elements = [], []
    for line in Path(pdb_path).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[17:20].strip() in exclude_residues:
            continue
        element = (line[76:78].strip() or line[12:16].strip()[0]).upper()
        if element == "H":
            continue
        coordinates.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        elements.append(element)
    if not coordinates:
        raise ValueError(f"No protein atoms found in {pdb_path}.")
    return np.array(coordinates), np.array(elements)


def read_ligand(pdb_path, residue_name, smiles=None):
    """Read a co-crystallized ligand and restore its bond orders from SMILES."""
    block = "\n".join(line for line in Path(pdb_path).read_text().splitlines()
                      if line.startswith("HETATM") and line[17:20].strip() == residue_name)
    if not block:
        raise ValueError(f"Residue {residue_name} is not present in {pdb_path}.")
    molecule = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=False)
    if molecule is None:
        raise ValueError(f"Could not parse residue {residue_name} from {pdb_path}.")
    template = Chem.MolFromSmiles(smiles or fetch_component_smiles(residue_name))
    if template is None:
        raise ValueError(f"Invalid SMILES for residue {residue_name}.")
    return AllChem.AssignBondOrdersFromTemplate(template, molecule)

def ligand_atom_properties(molecule):
    """Element symbols, atom classes and van der Waals radii of a ligand."""
    elements = np.array([atom.GetSymbol() for atom in molecule.GetAtoms()])
    classes = classify_atoms(elements)
    radii = np.array([VDW_RADII.get(symbol.upper(), 1.9) for symbol in elements])
    return elements, classes, radii


# --- The simplified energy function ---------------------------------------
VDW_RADII = {"C": 1.9, "N": 1.8, "O": 1.7, "S": 2.0, "P": 2.1,
             "F": 1.5, "CL": 1.8, "BR": 2.0, "I": 2.2}
TERM_WEIGHTS = {"gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
                "hydrophobic": -0.035069, "hbond": -0.587439}
ATOM_CLASSES = ("apolar", "polar", "other")
CLASS_RADII = {"apolar": 1.9, "polar": 1.7, "other": 2.0}


def classify_atoms(elements):
    """Index each atom as apolar (0), polar (1) or other (2) from its element."""
    elements = np.char.upper(np.asarray(elements, dtype=str))
    classes = np.full(len(elements), 2, dtype=np.int64)
    classes[np.isin(elements, ["C", "F", "CL", "BR", "I"])] = 0
    classes[np.isin(elements, ["N", "O"])] = 1
    return classes


def repulsion(surface_distance, soft_limit=1.0):
    """Overlap penalty: quadratic at first, linear past soft_limit."""
    overlap = np.clip(-surface_distance, 0.0, None)
    return np.where(overlap <= soft_limit, overlap**2,
                    soft_limit*(2.0*overlap - soft_limit))


def pair_energy(surface_distance, apolar_pair, polar_pair):
    """Energy of one atom pair as a function of the distance between surfaces."""
    d = surface_distance
    return (TERM_WEIGHTS["gauss1"]*np.exp(-(d/0.5)**2)
            + TERM_WEIGHTS["gauss2"]*np.exp(-((d - 3.0)/2.0)**2)
            + TERM_WEIGHTS["repulsion"]*repulsion(d)
            + TERM_WEIGHTS["hydrophobic"]*np.clip(1.5 - d, 0.0, 1.0)*apolar_pair
            + TERM_WEIGHTS["hbond"]*np.clip(-d/0.7, 0.0, 1.0)*polar_pair)


# --- The receptor precomputed on a grid ------------------------------------
class InteractionGrid:
    """Receptor interaction energy precomputed on a grid, one map per atom class."""

    def __init__(self, receptor_xyz, receptor_elements, center, size,
                 spacing=GRID_SPACING, cutoff=INTERACTION_CUTOFF, rows_per_band=8):
        self.center = np.asarray(center, float)
        self.spacing = float(spacing)
        self.shape = np.maximum((np.asarray(size, float)/spacing).astype(int) + 1, 2)
        self.origin = self.center - (self.shape - 1)*spacing/2.0

        radii = np.array([VDW_RADII.get(str(e).upper(), 1.9) for e in receptor_elements])
        reach = cutoff + radii + max(CLASS_RADII.values())
        half = (self.shape - 1)*spacing/2.0
        inside = np.all(np.abs(receptor_xyz - self.center) <= half + reach.max(), axis=1)
        if not inside.any():
            raise ValueError("No receptor atom is close enough to the box to be mapped.")
        xyz, radii, reach = receptor_xyz[inside], radii[inside], reach[inside]
        classes = classify_atoms(receptor_elements[inside])
        apolar, polar = (classes == 0).astype(float), (classes == 1).astype(float)
        self.n_receptor_atoms = int(inside.sum())

        axes = [self.origin[k] + spacing*np.arange(self.shape[k]) for k in range(3)]
        plane = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), axis=-1)
        maps = np.zeros((len(ATOM_CLASSES), *self.shape))
        for ix, x in enumerate(axes[0]):
            near_x = np.abs(xyz[:, 0] - x) <= reach
            if not near_x.any():
                continue
            slab, slab_radii, slab_reach = xyz[near_x], radii[near_x], reach[near_x]
            slab_apolar, slab_polar = apolar[near_x], polar[near_x]
            for y0 in range(0, self.shape[1], rows_per_band):
                y1 = min(y0 + rows_per_band, self.shape[1])
                near_y = ((slab[:, 1] >= axes[1][y0] - slab_reach)
                          & (slab[:, 1] <= axes[1][y1 - 1] + slab_reach))
                if not near_y.any():
                    continue
                neighbours = slab[near_y]
                neighbour_radii = slab_radii[near_y][None, :]
                points = np.concatenate(
                    [np.full((y1 - y0, self.shape[2], 1), x), plane[y0:y1]],
                    axis=-1).reshape(-1, 3)
                distance = np.sqrt(((points[:, None, :] - neighbours[None, :, :])**2).sum(-1))
                for index, atom_class in enumerate(ATOM_CLASSES):
                    ligand_radius = CLASS_RADII[atom_class]
                    energy = pair_energy(
                        distance - (neighbour_radii + ligand_radius),
                        slab_apolar[near_y][None, :] if atom_class == "apolar" else 0.0,
                        slab_polar[near_y][None, :] if atom_class == "polar" else 0.0)
                    within = distance < cutoff + neighbour_radii + ligand_radius
                    maps[index, ix, y0:y1] = np.where(within, energy, 0.0).sum(1).reshape(
                        y1 - y0, self.shape[2])

        self.maps = np.ascontiguousarray(maps)
        self._values = self.maps.reshape(-1)
        nx, ny, nz = self.shape
        self._strides = (ny*nz, nz, 1, nx*ny*nz)

    def __call__(self, xyz, classes, outside_penalty=OUTSIDE_PENALTY):
        """Interpolated receptor energy of one or many poses, summed over atoms."""
        batch_shape = xyz.shape[:-1]
        points = xyz.reshape(-1, 3)
        fractional = (points - self.origin)/self.spacing
        corner = np.floor(fractional).astype(np.int64)
        outside = ((corner < 0) | (corner >= self.shape - 1)).any(axis=1)
        np.clip(corner, 0, self.shape - 2, out=corner)
        weight = np.clip(fractional - corner, 0.0, 1.0)

        sx, sy, sz, sc = self._strides
        base = (np.broadcast_to(classes, batch_shape).reshape(-1)*sc
                + corner[:, 0]*sx + corner[:, 1]*sy + corner[:, 2])
        values = self._values
        u, v, w = weight[:, 0], weight[:, 1], weight[:, 2]
        c00 = values[base]*(1 - w) + values[base + sz]*w
        c01 = values[base + sy]*(1 - w) + values[base + sy + sz]*w
        c10 = values[base + sx]*(1 - w) + values[base + sx + sz]*w
        c11 = values[base + sx + sy]*(1 - w) + values[base + sx + sy + sz]*w
        energy = (c00*(1 - v) + c01*v)*(1 - u) + (c10*(1 - v) + c11*v)*u
        return (energy + outside_penalty*outside).reshape(batch_shape).sum(axis=-1)


def box_around(coordinates, margin=BOX_MARGIN):
    """Centre and size of a box enclosing a set of coordinates, with a margin."""
    coordinates = np.asarray(coordinates, float)
    if coordinates.size == 0:
        raise ValueError("No coordinates were given to place the search box around.")
    return coordinates.mean(axis=0), coordinates.max(0) - coordinates.min(0) + 2*margin


# --- Representing a pose ----------------------------------------------------
ROTATABLE_SMARTS = ("[!$(*#*)&!D1&!$(C([CH3])([CH3])[CH3])]"
                    "-!@[!$(*#*)&!D1&!$(C([CH3])([CH3])[CH3])]")


def find_rotatable_bonds(molecule, smarts=ROTATABLE_SMARTS):
    """Single, acyclic, non-terminal bonds, which are the torsional variables."""
    pattern = Chem.MolFromSmarts(smarts)
    bonds = []
    for i, j in molecule.GetSubstructMatches(pattern):
        bond = molecule.GetBondBetweenAtoms(i, j)
        if bond is None or bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        bonds.append((i, j))
    return bonds


def build_torsion_tree(molecule, bonds, root=None):
    """Order the rotatable bonds outward from a root atom and list what each moves."""
    n_atoms = molecule.GetNumAtoms()
    neighbours = [[] for _ in range(n_atoms)]
    for bond in molecule.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        neighbours[a].append(b)
        neighbours[b].append(a)

    positions = molecule.GetConformer().GetPositions()
    if root is None:
        root = int(np.argmin(((positions - positions.mean(0))**2).sum(1)))

    depth, queue = {root: 0}, [root]
    while queue:
        atom = queue.pop(0)
        for other in neighbours[atom]:
            if other not in depth:
                depth[other] = depth[atom] + 1
                queue.append(other)

    branches = []
    for i, j in bonds:
        anchor, pivot = (i, j) if depth[i] <= depth[j] else (j, i)
        seen, stack = {anchor, pivot}, [pivot]
        while stack:
            atom = stack.pop()
            for other in neighbours[atom]:
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        moving = np.array(sorted(seen - {anchor, pivot}), dtype=np.int64)
        branches.append((depth[anchor], anchor, pivot, moving))
    branches.sort(key=lambda item: item[0])
    return [(anchor, pivot, moving) for _, anchor, pivot, moving in branches], root


def quaternion_matrices(quaternions):
    """Rotation matrices (n, 3, 3) from a batch of quaternions (n, 4)."""
    q = np.atleast_2d(np.asarray(quaternions, float))
    q = q/np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], axis=1),
        np.stack([2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], axis=1),
        np.stack([2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)], axis=1)], axis=1)


class PoseBuilder:
    """Turns pose vectors into ligand coordinates, one or many at a time."""

    def __init__(self, coordinates, branches, root):
        self.base = np.asarray(coordinates, float)
        self.branches = branches
        self.root = int(root)
        self.n_torsions = len(branches)
        self.size = 7 + self.n_torsions

    def __call__(self, states):
        states = np.atleast_2d(np.asarray(states, float))
        if states.shape[1] != self.size:
            raise ValueError(f"A pose needs {self.size} values (3 position, 4 orientation, "
                             f"{self.n_torsions} torsions), got {states.shape[1]}.")
        xyz = np.repeat(self.base[None, :, :], len(states), axis=0)
        for angle, (anchor, pivot, moving) in zip(states[:, 7:].T, self.branches):
            if moving.size == 0:
                continue
            origin = xyz[:, pivot, :][:, None, :]
            axis = xyz[:, pivot, :] - xyz[:, anchor, :]
            axis = axis/np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
            axis = axis[:, None, :]
            offset = xyz[:, moving, :] - origin
            cosine, sine = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
            projection = (offset*axis).sum(axis=2)[:, :, None]
            xyz[:, moving, :] = (origin + offset*cosine + np.cross(axis, offset)*sine
                                 + axis*projection*(1 - cosine))
        anchor_point = xyz[:, self.root, :][:, None, :]
        rotation = quaternion_matrices(states[:, 3:7])
        return np.einsum("nij,nkj->nki", rotation, xyz - anchor_point) + states[:, None, :3]


# --- Scoring a pose -----------------------------------------------------------
def flexible_pairs(molecule, branches, min_separation=4):
    """Atom pairs whose distance can change when the torsions move."""
    moved_by = np.zeros((len(branches), molecule.GetNumAtoms()), bool)
    for index, (_, pivot, moving) in enumerate(branches):
        moved_by[index, moving] = True
        moved_by[index, pivot] = True
    separation = Chem.GetDistanceMatrix(molecule)
    first, second = np.where(np.triu(separation, 1) >= min_separation)
    keep = np.array([(moved_by[:, a] ^ moved_by[:, b]).any()
                     for a, b in zip(first, second)], bool)
    return first[keep], second[keep]


class ScoringFunction:
    """Receptor interaction energy of a pose plus the ligand's internal clashes."""

    def __init__(self, grid, builder, classes, radii, internal_pairs,
                 outside_penalty=OUTSIDE_PENALTY):
        self.grid = grid
        self.builder = builder
        self.classes = np.asarray(classes)
        self.outside_penalty = float(outside_penalty)
        self.first, self.second = internal_pairs
        radii = np.asarray(radii)
        self.pair_radii = radii[self.first] + radii[self.second]
        self.evaluations = 0

    def __call__(self, states):
        states = np.atleast_2d(states)
        self.evaluations += len(states)
        xyz = self.builder(states)
        interaction = self.grid(xyz, self.classes, self.outside_penalty)
        offset = xyz[:, self.first, :] - xyz[:, self.second, :]
        distance = np.sqrt(np.einsum("nij,nij->ni", offset, offset)) - self.pair_radii
        internal = repulsion(distance).sum(axis=1)
        return interaction + TERM_WEIGHTS["repulsion"]*internal


# --- Search space and evaluation budget ---------------------------------------
@dataclass
class SearchResult:
    method: str
    run: int
    best_energy: float
    best_state: np.ndarray
    evaluations: int
    trace: np.ndarray             # (steps, 2): evaluations spent, best energy so far


class BudgetExhausted(Exception):
    """Raised inside a run when its allowance of energy evaluations is spent."""


class SearchSpace:
    """Bounds and random sampling of the pose variables."""

    def __init__(self, lower, upper, n_torsions):
        self.lower = np.asarray(lower, float)
        self.upper = np.asarray(upper, float)
        self.n_torsions = int(n_torsions)
        self.size = 7 + self.n_torsions

    def sample(self, n, rng):
        """n random poses: uniform position, uniform orientation, uniform torsions."""
        states = np.empty((n, self.size))
        states[:, :3] = rng.uniform(self.lower, self.upper, size=(n, 3))
        quaternions = rng.normal(size=(n, 4))
        states[:, 3:7] = quaternions/np.linalg.norm(quaternions, axis=1, keepdims=True)
        states[:, 7:] = rng.uniform(-np.pi, np.pi, size=(n, self.n_torsions))
        return states

    def clip(self, states):
        """Keep the reference atom inside the box and the torsions in [-pi, pi]."""
        np.clip(states[:, :3], self.lower, self.upper, out=states[:, :3])
        states[:, 7:] = (states[:, 7:] + np.pi) % (2*np.pi) - np.pi
        return states


def normalize_quaternions(states):
    """Rescale the orientation of every pose to a unit quaternion."""
    quaternions = states[:, 3:7]
    states[:, 3:7] = quaternions/np.maximum(
        np.linalg.norm(quaternions, axis=1, keepdims=True), 1e-12)
    return states


def variable_scale(size, translation=0.6, orientation=0.15, torsion=0.3):
    """Natural step of each variable: angstroms, quaternion units and radians."""
    scale = np.full(size, float(torsion))
    scale[:3] = translation
    scale[3:7] = orientation
    return scale


class Budget:
    """Counts scored poses and keeps the best pose of every repetition."""

    def __init__(self, score, limit, n_runs=1, trace_every=50):
        self.score = score
        self.limit = int(limit)
        self.n_runs = int(n_runs)
        self.trace_every = int(trace_every)
        self.used = 0
        self.best = np.full(n_runs, np.inf)
        self.best_state = [None]*n_runs
        self.trace = [[] for _ in range(n_runs)]

    @property
    def exhausted(self):
        return self.used >= self.limit

    def __call__(self, states, runs=None):
        """Score a batch of poses, one per run or many for a single run."""
        if self.exhausted:
            raise BudgetExhausted
        states = np.atleast_2d(states)
        values = self.score(states)
        self.used += len(states)
        runs = np.zeros(len(states), int) if runs is None else np.asarray(runs)
        for run in np.unique(runs):
            members = np.flatnonzero(runs == run)
            champion = members[int(np.argmin(values[members]))]
            if values[champion] < self.best[run]:
                self.best[run] = values[champion]
                self.best_state[run] = states[champion].copy()
            spent = self.used/self.n_runs      # evaluations charged to one repetition
            if (not self.trace[run]) or spent - self.trace[run][-1][0] >= self.trace_every:
                self.trace[run].append((spent, self.best[run]))
        return values

    def results(self, method):
        return [SearchResult(method, run, float(self.best[run]), self.best_state[run],
                             self.used//self.n_runs, np.array(self.trace[run], float))
                for run in range(self.n_runs)]


# --- Simulated annealing ----------------------------------------------------
def random_move(states, rng, translation_step, rotation_step, torsion_step, space=None):
    """Random displacement, rotation and twist applied to every pose."""
    moved = states.copy()
    n = len(states)
    moved[:, :3] += rng.normal(scale=translation_step, size=(n, 3))

    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = rng.normal(scale=rotation_step, size=n)/2.0
    delta = np.concatenate([np.cos(angle)[:, None], np.sin(angle)[:, None]*axis], axis=1)
    w1, x1, y1, z1 = delta.T
    w2, x2, y2, z2 = moved[:, 3:7].T
    moved[:, 3:7] = np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2,
                              w1*x2 + x1*w2 + y1*z2 - z1*y2,
                              w1*y2 - x1*z2 + y1*w2 + z1*x2,
                              w1*z2 + x1*y2 - y1*x2 + z1*w2], axis=1)
    moved[:, 7:] += rng.normal(scale=torsion_step, size=(n, states.shape[1] - 7))
    normalize_quaternions(moved)
    return space.clip(moved) if space is not None else moved


def simulated_annealing(score, space, budget, rng, n_runs=1,
                        initial_temperature=10.0, final_temperature=0.05, n_cycles=60,
                        translation_step=1.5, rotation_step=0.6, torsion_step=0.6,
                        step_reduction=0.97):
    """Monte Carlo simulated annealing over the pose variables."""
    counter = Budget(score, budget, n_runs)
    runs = np.arange(n_runs)
    state = space.sample(n_runs, rng)
    try:
        current = counter(state, runs)
        steps = max(counter.limit//(n_runs*n_cycles), 1)
        cooling = (final_temperature/initial_temperature)**(1.0/max(n_cycles - 1, 1))
        temperature = initial_temperature
        translation, rotation, torsion = translation_step, rotation_step, torsion_step
        for _ in range(n_cycles):
            for _ in range(steps):
                candidate = random_move(state, rng, translation, rotation, torsion, space)
                value = counter(candidate, runs)
                uphill = np.exp(np.clip((current - value)/temperature, -700, 0))
                accepted = (value <= current) | (rng.random(n_runs) < uphill)
                state = np.where(accepted[:, None], candidate, state)
                current = np.where(accepted, value, current)
            temperature *= cooling
            translation *= step_reduction
            rotation *= step_reduction
            torsion *= step_reduction
    except BudgetExhausted:
        pass
    return counter.results("SA")

simulated_annealing.runs_in_parallel = True   # its repetitions share one Budget


# --- Solis-Wets local search -------------------------------------------------
def solis_wets(score, states, counter, rng, runs=None, max_steps=200, rho=1.0,
               minimum_rho=0.01, expansion=2.0, contraction=0.5,
               successes_needed=4, failures_needed=4, space=None, scale=None):
    """Adaptive random local search, biased toward directions that recently worked."""
    states = np.atleast_2d(states).copy()
    n = len(states)
    runs = np.zeros(n, int) if runs is None else np.asarray(runs)
    scale = variable_scale(states.shape[1]) if scale is None else np.asarray(scale, float)
    values = counter(states, runs)
    bias = np.zeros_like(states)
    rho = np.full(n, float(rho))
    successes, failures = np.zeros(n, int), np.zeros(n, int)

    for _ in range(max_steps):
        active = rho > minimum_rho
        if not active.any() or counter.exhausted:
            break
        deviate = rng.normal(size=states.shape)*rho[:, None]*scale
        for direction in (1.0, -1.0):
            trial = normalize_quaternions(states + direction*(bias + deviate))
            if space is not None:
                space.clip(trial)
            trial_values = counter(trial, runs)
            improved = active & (trial_values < values)
            if improved.any():
                states = np.where(improved[:, None], trial, states)
                values = np.where(improved, trial_values, values)
                bias = np.where(improved[:, None], 0.4*bias + 0.2*direction*deviate, bias)
                successes += improved
                failures = np.where(improved, 0, failures)
            active = active & ~improved
            if not active.any():
                break

        bias = np.where(active[:, None], 0.5*bias, bias)
        failures += active
        successes = np.where(active, 0, successes)
        grow, shrink = successes >= successes_needed, failures >= failures_needed
        rho = np.where(grow, rho*expansion, np.where(shrink, rho*contraction, rho))
        successes = np.where(grow, 0, successes)
        failures = np.where(shrink, 0, failures)
    return states, values


# --- Genetic algorithm and its Lamarckian variant -----------------------------
def mutate(states, rng, scale, space=None, mutation_rate=0.1, heavy_tail=True):
    """Mutate each pose variable independently, with occasional large jumps."""
    mutated = states.copy()
    hits = rng.random(mutated.shape) < mutation_rate
    steps = (rng.standard_cauchy(mutated.shape) if heavy_tail
             else rng.normal(size=mutated.shape))
    mutated += np.where(hits, np.clip(steps, -20, 20)*scale, 0.0)
    normalize_quaternions(mutated)
    return space.clip(mutated) if space is not None else mutated


def tournament(values, rng, n, size=3):
    """Pick n parents, each the best of a small random sample."""
    candidates = rng.integers(0, len(values), size=(n, size))
    return candidates[np.arange(n), np.argmin(values[candidates], axis=1)]


def evolve(score, space, budget, rng, population_size=150, crossover_rate=0.8,
           mutation_rate=0.1, mutation_scale=1.0, elites=2, tournament_size=3,
           local_search_fraction=0.0, local_search_steps=100, method="GA"):
    """One run of a genetic algorithm, with or without the Lamarckian local search."""
    if population_size <= elites:
        raise ValueError("population_size must be larger than the number of elites.")
    counter = Budget(score, budget, 1)
    scale = variable_scale(space.size)*mutation_scale
    try:
        population = space.sample(population_size, rng)
        values = counter(population)
        while not counter.exhausted:
            ranking = np.argsort(values)
            n_children = population_size - elites
            first = population[tournament(values, rng, n_children, tournament_size)]
            second = population[tournament(values, rng, n_children, tournament_size)]
            swap = ((rng.random(first.shape) < 0.5)
                    & (rng.random((n_children, 1)) < crossover_rate))
            children = normalize_quaternions(np.where(swap, second, first))
            children = mutate(children, rng, scale, space, mutation_rate)

            population = np.vstack([population[ranking[:elites]], children])
            values = np.concatenate([values[ranking[:elites]], counter(children)])

            n_local = int(round(local_search_fraction*population_size))
            if n_local and not counter.exhausted:
                chosen = rng.choice(population_size, size=n_local, replace=False)
                refined, refined_values = solis_wets(score, population[chosen], counter, rng,
                                                     max_steps=local_search_steps, space=space)
                population[chosen] = refined
                values[chosen] = refined_values
    except BudgetExhausted:
        pass
    return counter.results(method)[0]


def genetic_algorithm(score, space, budget, rng, n_runs=1, **options):
    """Traditional genetic algorithm: selection, crossover and mutation only."""
    results = []
    for run in range(n_runs):
        result = evolve(score, space, budget, rng, local_search_fraction=0.0,
                        method="GA", **options)
        result.run = run
        results.append(result)
    return results


def lamarckian_genetic_algorithm(score, space, budget, rng, n_runs=1,
                                 local_search_fraction=0.25, local_search_steps=100,
                                 **options):
    """Genetic algorithm whose individuals keep what the local search finds."""
    results = []
    for run in range(n_runs):
        result = evolve(score, space, budget, rng, method="LGA",
                        local_search_fraction=local_search_fraction,
                        local_search_steps=local_search_steps, **options)
        result.run = run
        results.append(result)
    return results


# --- Running several methods under one budget ---------------------------------
def compare_methods(score, space, budget, n_runs, seed, methods=None, verbose=True):
    """Run every search method under the same budget and collect the results.

    `methods` maps a name to a function with the signature
    `(score, space, budget, rng, n_runs=...) -> list[SearchResult]`. A method
    whose repetitions share one Budget object is marked with the attribute
    `runs_in_parallel` and receives `budget*n_runs`, so that every method still
    spends `budget` evaluations per repetition.
    """
    methods = methods or {"SA": simulated_annealing,
                          "GA": genetic_algorithm,
                          "LGA": lamarckian_genetic_algorithm}
    results = []
    for name, method in methods.items():
        rng = np.random.default_rng(seed)
        total = budget*n_runs if getattr(method, "runs_in_parallel", False) else budget
        results.extend(method(score, space, total, rng, n_runs=n_runs))
        if verbose:
            print(f"{name}: {n_runs} runs of {budget:,} evaluations")
    return results


# --- Reporting ----------------------------------------------------------------
def pose_rmsd(state, builder, reference):
    """Symmetry-corrected RMSD, in angstroms, between a pose and a reference ligand."""
    probe = Chem.Mol(reference)
    conformer = probe.GetConformer()
    for index, position in enumerate(builder(np.atleast_2d(state))[0]):
        conformer.SetAtomPosition(index, position.tolist())
    return float(rdMolAlign.CalcRMS(probe, reference))


def results_table(results, builder, reference, threshold=RMSD_THRESHOLD):
    """One row per run: energy, RMSD and whether the experimental pose was found."""
    table = pd.DataFrame([{"method": result.method,
                           "run": result.run,
                           "evaluations": result.evaluations,
                           "best_energy": round(result.best_energy, 3),
                           "rmsd": round(pose_rmsd(result.best_state, builder, reference), 3)}
                          for result in results])
    table["reproduced"] = table["rmsd"] <= threshold
    return table


def summarize(table):
    """Mean and best values per method, as search comparisons usually report them."""
    summary = table.groupby("method", sort=False).agg(
        runs=("run", "count"),
        mean_energy=("best_energy", "mean"),
        lowest_energy=("best_energy", "min"),
        mean_rmsd=("rmsd", "mean"),
        lowest_rmsd=("rmsd", "min"),
        reproduced=("reproduced", "sum")).reset_index()
    summary["reproduced"] = (summary["reproduced"].astype(str) + "/"
                             + summary["runs"].astype(str))
    return summary.round(3)


# --- Convergence curves -------------------------------------------------------
def convergence_frame(results):
    """Long table with the running best energy of every run."""
    frames = [pd.DataFrame({"method": result.method, "run": result.run,
                            "evaluations": result.trace[:, 0],
                            "best_energy": result.trace[:, 1]})
              for result in results if len(result.trace)]
    if not frames:
        raise ValueError("No convergence data was recorded.")
    return pd.concat(frames, ignore_index=True)


def plot_convergence(traces, reference_energy=None, ax=None, colours=("#4C72B0", "#DD8452", "#55A868")):
    """Median running best energy per method, with the spread across repetitions."""
    ax = ax or plt.subplots(figsize=(7, 4.2))[1]
    lowest_median = None
    for (method, group), colour in zip(traces.groupby("method", sort=False), colours):
        curves = group.pivot_table(index="evaluations", columns="run",
                                   values="best_energy").ffill()
        median = curves.median(axis=1)
        lowest_median = min(float(median.min()),
                            lowest_median if lowest_median is not None else float(median.min()))
        ax.plot(curves.index, median, label=method, color=colour)
        ax.fill_between(curves.index, curves.min(axis=1), curves.max(axis=1),
                        alpha=0.15, color=colour)
    if reference_energy is not None:
        ax.axhline(reference_energy, color="grey", linestyle="--", linewidth=1,
                   label="experimental pose")
    # Both ends of the axis are clipped to the range where the comparison happens. The first
    # evaluations start from random poses whose energy is orders of magnitude above anything
    # that follows, and the shaded spread can dip well below every median curve; left to
    # autoscale, the whole comparison collapses into a flat line at the bottom of the figure.
    floor = min(lowest_median, reference_energy) if reference_energy is not None else lowest_median
    ax.set_ylim(floor - 1.0,
                float(traces.groupby("method")["best_energy"].quantile(0.9).max()))
    ax.set_xlabel("energy evaluations")
    ax.set_ylabel("best energy found")
    ax.set_title("Convergence under an equal evaluation budget")
    ax.legend()
    return ax
