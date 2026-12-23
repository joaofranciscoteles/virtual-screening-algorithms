# Virtual Screening Algorithms — reference implementations

This repository holds one Jupyter notebook per technique described in the review
*Virtual Screening Algorithms in Drug Discovery: A Comparative Review of Similarity-Based,
Machine Learning, Structure-Based, and Optimization Approaches*
(M. Emanuel, J. Teles, **Drugs and Drug Candidates**, 2026).

Each notebook answers the same three questions the review asks of every technique: **what the
algorithm does**, **what the published literature reports for it**, and **what it looks like on
a worked example**. They are written for readers who come from the health sciences rather than
from computing, so every step is explained in plain language and the result of every step is
drawn.

**The notebooks are published with their outputs.** Figures, tables and printed values are
stored in the files, so they can be read from beginning to end on GitHub — or in Jupyter —
without installing anything or running a single cell. Installing is only needed to change
something and see the effect.

## How a notebook is organised

| Section | What it holds |
|---|---|
| Objective and overview | What the technique does, in plain language, and what the published literature reports for it, with the numbers from the review |
| Inputs and setup | What goes in, what comes out, and what has to be installed |
| Parameters | Every setting in one cell, with the ones chosen for the example marked as such |
| Data preparation | Where the molecules or structures come from, and how they are cleaned |
| Implementation with a worked example | The method itself, built up in small pieces, each one run and drawn |
| Results, limitations and references | What the example produced, what the method cannot do, a summary table, and the studies cited |

The seven notebooks of the similarity-based category were written first and follow a slightly
lighter version of the same plan.

## Contents

### 1. Similarity-based algorithms (review §3.1)

| Notebook | Technique |
|---|---|
| [`scaffold_based_screening`](similarity-based-algorithms/scaffold_based_screening) | Scaffold-based screening |
| [`fingerprints`](similarity-based-algorithms/fingerprints) | Molecular fingerprints (Morgan/ECFP and MACCS) |
| [`2d_3d_structural_similarity`](similarity-based-algorithms/2d_3d_structural_similarity) | 2D/3D structural similarity |
| [`substructure_search`](similarity-based-algorithms/substructure_search) | Substructure search |
| [`shape_based_screening`](similarity-based-algorithms/shape_based_screening) | Shape-based screening |
| [`pharmacophore_modeling`](similarity-based-algorithms/pharmacophore_modeling) | Pharmacophore modeling |
| [`query_based_filtering`](similarity-based-algorithms/query_based_filtering) | Query-based filtering |

### 2. Machine learning-based algorithms (review §3.2)

| Notebook | Technique |
|---|---|
| [`artificial_neural_networks`](machine-learning-based-algorithms/artificial_neural_networks) | Artificial neural networks |
| [`support_vector_machines`](machine-learning-based-algorithms/support_vector_machines) | Support vector machines |
| [`decision_trees_and_random_forest`](machine-learning-based-algorithms/decision_trees_and_random_forest) | Decision trees and random forests |
| [`k_nearest_neighbors`](machine-learning-based-algorithms/k_nearest_neighbors) | k-nearest neighbors |
| [`naive_bayes_and_bayesian_techniques`](machine-learning-based-algorithms/naive_bayes_and_bayesian_techniques) | Naive Bayes and Bayesian techniques |
| [`graph_neural_networks`](machine-learning-based-algorithms/graph_neural_networks) | Graph neural networks |
| [`deep_learning`](machine-learning-based-algorithms/deep_learning) | Deep learning (CNNs, RNNs, autoencoders) |
| [`ensemble_models`](machine-learning-based-algorithms/ensemble_models) | Ensemble models (stacking, voting) |
| [`semi_supervised_learning`](machine-learning-based-algorithms/semi_supervised_learning) | Semi-supervised learning |

### 3. Structure-based algorithms (review §3.3)

| Notebook | Technique |
|---|---|
| [`molecular_docking`](structure-based-algorithms/molecular_docking) | Batch docking with AutoDock Vina |
| [`scoring_functions`](structure-based-algorithms/scoring_functions) | CNN rescoring of docking poses |
| [`molecular_dynamics`](structure-based-algorithms/molecular_dynamics) | Molecular dynamics with RMSD/RMSF diagnostics |
| [`mm_pb_gbsa_and_free_energy_calculation`](structure-based-algorithms/mm_pb_gbsa_and_free_energy_calculation) | MM-GBSA rescoring |
| [`homology_modeling`](structure-based-algorithms/homology_modeling) | Template-based homology modeling |
| [`active_site_and_cavity_identification`](structure-based-algorithms/active_site_and_cavity_identification) | Cavity detection and druggability |
| [`energy_and_interaction_decomposition`](structure-based-algorithms/energy_and_interaction_decomposition) | Per-residue energy decomposition |

### 4. Optimization and meta-heuristic algorithms (review §3.4)

| Notebook | Technique |
|---|---|
| [`genetic_algorithms`](optimization-and-meta-heuristic-algorithms/genetic_algorithms) | Pose search with simulated annealing, a genetic algorithm and the Lamarckian variant |
| [`molecule_evolution_ga`](optimization-and-meta-heuristic-algorithms/genetic_algorithms) | A genetic algorithm that evolves molecules |
| [`ant_colony_optimization`](optimization-and-meta-heuristic-algorithms/ant_colony_optimization) | Ant colony optimization |
| [`tabu_search`](optimization-and-meta-heuristic-algorithms/tabu_search) | Tabu search over torsion angles |
| [`differential_evolution_algorithms`](optimization-and-meta-heuristic-algorithms/differential_evolution_algorithms) | Differential evolution |
| [`monte_carlo_and_mcmc`](optimization-and-meta-heuristic-algorithms/monte_carlo_and_mcmc) | Metropolis Monte Carlo with local refinement |
| [`particle_swarm_optimization`](optimization-and-meta-heuristic-algorithms/particle_swarm_optimization) | Particle swarm optimization |

### 5. Other and emerging approaches (review §3.5)

| Notebook | Technique |
|---|---|
| [`ultra_large_scale`](other-and-emerging-approaches/ultra_large_scale) | Structure-based screening at ultra-large scale |
| [`focused_library_screening`](other-and-emerging-approaches/focused_library_screening) | Focused library screening |
| [`fragment_based_screening`](other-and-emerging-approaches/fragment_based_screening) | Fragment-based screening |
| [`generative_ai`](other-and-emerging-approaches/generative_ai) | Generative AI |
| [`active_chemistry`](other-and-emerging-approaches/active_chemistry) | Active chemistry and AI-driven synthesis |
| [`hybrid_approaches`](other-and-emerging-approaches/hybrid_approaches) | Hybrid approaches |

Ligand-based screening (§3.5.1) has no notebook of its own: the review defers its methods to
§3.1 and §3.2, where they are already implemented, and treats it here only as a component of
the hybrid approaches.

## Shared code

Two modules hold machinery that several notebooks need, so that "the same energy function" is
literally the same code rather than a copy:

- [`optimization-and-meta-heuristic-algorithms/pose_search_common.py`](optimization-and-meta-heuristic-algorithms/pose_search_common.py)
  — the simplified energy function, the receptor grid, the pose representation and the genetic
  algorithm used as a reference. Everything in it is introduced and documented in
  `genetic_algorithms/genetic_algorithms.ipynb`.
- [`other-and-emerging-approaches/docking_common.py`](other-and-emerging-approaches/docking_common.py)
  — a receptor pocket turned into a grid and a function that docks one SMILES string into it.
  It imports the module above, **from the other folder**, so the two categories share one
  docking engine. Keep the folder layout as it is, or those imports break.

## Running the notebooks

Most of the repository needs nothing but Python and pip:

```
pip install -r requirements.txt
```

That covers categories 1, 2, 4 and 5 in full.

**Category 3 is the exception.** OpenMM, OpenFF, MDTraj, PDBFixer, Fpocket and Modeller are not
on PyPI, so those notebooks need the conda environment:

```
conda env create -f environment.yml
conda activate virtual-screening
```

Three external programs are installed separately:

| Program | Needed by | Note |
|---|---|---|
| AutoDock Vina | `molecular_docking`, `scoring_functions` | Download the binary from the [releases page](https://github.com/ccsb-scripps/AutoDock-Vina/releases) and put it on PATH |
| Fpocket | `active_site_and_cavity_identification` | `conda install -c conda-forge fpocket`; no native Windows build, so use WSL or Linux |
| Modeller | `homology_modeling` | Free for academic non-profit institutions, but it needs a licence key requested at [salilab.org](https://salilab.org/modeller/registration.html) |

`homology_modeling` needs that licence key to run, so its stored outputs come from a run on a
licensed machine. A reader without a key can still read the notebook as it stands, like every
other one in the repository, but cannot reproduce it.

## Data

Every notebook downloads its own data — from ChEMBL, PubChem, the RCSB PDB or DUD-E — and keeps
it under `data/` next to the notebook. Those files are committed, so a reader who is offline, or
who hits a server that has changed since, still sees exactly the data the stored results came
from. The rankings a notebook writes on each run (`*_predictions.csv` and similar) are not
committed.

## Citing

If you use these notebooks, please cite the review they accompany:

> Emanuel, M.; Teles, J. Virtual Screening Algorithms in Drug Discovery: A Comparative Review of
> Similarity-Based, Machine Learning, Structure-Based, and Optimization Approaches.
> *Drugs and Drug Candidates*, 2026.
