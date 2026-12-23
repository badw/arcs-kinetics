<p align="center">
  <img src="./static/ARCS-Kinetics_Logo.png" width="200" alt="ARCS-Kinetics logo">
</p>

<h2 align="center">ARCS-Kinetics: Automated Reactions for CO<sub>2</sub> Storage (with Kinetics)</h2>

Version 0.1.0

! currently a working sandbox 

### Installation

```
git clone https://github.com/badw/arcs-kinetics.git
cd arcs-kinetics
pip install . 
```

### How arcskin works

#### Overview

`arcskin run A B` takes one pair of molecules through the four stages below. `arcskin network` repeats this for pair after pair until steps with low enough barriers connect the overall reaction.

```mermaid
flowchart LR
    IN["Two SMILES<br/>A + B"] --> NR["1. Nanoreactor<br/>xtb MD of packed clusters"]
    NR --> AN["2. Analysis<br/>species in the MD frames<br/>→ candidate pathways"]
    AN --> NEB["3. NEB<br/>barrier of each pathway"]
    NEB --> NA["4. NEB analysis<br/>checks, frequencies,<br/>best pathways"]
    NA --> DB[("Database")]
    DB -.->|"network: next pairs"| IN
```

Each stage, step by step (click to expand):

<details>
<summary><b>Network search (<code>arcskin network</code>)</b></summary>

```mermaid
flowchart TD
    R["Overall reaction<br/>e.g. 2 NO + O2 → 2 NO2"] --> E["Explore the flask: every state reachable<br/>with usable steps in the database (Ea ≤ --max-ea)"]
    E --> D{"Products<br/>reached?"}
    D -->|"yes"| M["Report the mechanism with the<br/>lowest rate-limiting barrier"]
    D -->|"yes, with --best"| P
    D -->|"no"| P["Proposed steps: NEB of A + B → exactly<br/>the products still missing"]
    P --> X["Decompositions: NEB of every<br/>one-bond split X → A + B"]
    X --> G["Next generation: pairs that can meet<br/>in a reachable flask and have not been run"]
    G --> MD["Start the MD of every pair<br/>in the generation at once"]
    MD --> RUN["Each pair: analysis, NEB, NEB analysis<br/>(pathways that complete the reaction first)"]
    RUN --> E
    G -->|"none left, or --max-runs /<br/>--max-generations reached"| M
```

</details>

<details>
<summary><b>1. Nanoreactor (<code>nanoreactor_run.py</code>)</b></summary>

```mermaid
flowchart TD
    S["SMILES A, B"] --> EMB["Embed each molecule in 3D<br/>RDKit ETKDG + MMFF"]
    EMB --> PACK["Pack --num-molecules copies of each into a sphere,<br/>randomly rotated, ≥ --min-dist apart;<br/>--num-runs different clusters (seeds)"]
    S --> SPIN["Charge and unpaired electrons:<br/>triplets such as O2 keep theirs, radicals pair up"]
    PACK --> XTB["xtb MD of every seed at once, 1 thread each:<br/>GFN2-xTB, NVT at --temperature for --time ps,<br/>confining wall, 3000 K electronic temperature"]
    SPIN --> XTB
    XTB --> TJ["Frames every 5 fs → trajectories.json<br/>(xtb seed folders then deleted)"]
```

</details>

<details>
<summary><b>2. Analysis (<code>nanoreactor_analysis.py</code>)</b></summary>

```mermaid
flowchart TD
    F["MD frames<br/>every --skip-step-th"] --> RF["Relax each frame<br/>batch_relax, --frame-model"]
    RF --> SPL["Split into molecules<br/>OpenBabel bond perception"]
    SPL --> RM["Relax each molecule on its own<br/>batch_relax"]
    RM --> SYM["Symmetrise with pymatgen,<br/>SMILES from OpenBabel"]
    SYM --> FIL["Keep new species that fit in A + B;<br/>merge duplicates: InChIKey, Morgan similarity"]
    FIL --> COMB["Pathways: sets of species that use<br/>exactly the atoms of A + B"]
    COMB --> EN["Energy of each species: relaxed alone,<br/>in its ground spin state, --model"]
    EN --> PW["Candidate pathways A + B → products<br/>with reaction energy dE"]
```

</details>

<details>
<summary><b>3. NEB (<code>neb.py</code>)</b></summary>

```mermaid
flowchart TD
    PW["Pathway<br/>A + B → C + D"] --> MAP["Atom mapping:<br/>fewest bonds broken and formed"]
    MAP --> ENDS["Endpoints: products embedded once, each reactant<br/>Kabsch-aligned onto them, placed at contact distance"]
    ENDS --> SP["Spin: ground multiplicity of each molecule;<br/>lowest total spin both sides reach;<br/>if radicals form or recombine, follow the lower of 2 spin states"]
    SP --> REL["Relax the ends: reactant complex together,<br/>product molecules one at a time"]
    REL --> MIN["Frequencies: push every molecule<br/>off saddle points to a true minimum"]
    MIN --> BAND["NEB: IDPP interpolation, FIRE,<br/>then climbing image; --n-images, --fmax"]
    BAND --> TS["Sella: optimise the highest image to the<br/>saddle point; skip with --no-refine-ts"]
```

</details>

<details>
<summary><b>4. NEB analysis (<code>neb.py</code>, <code>vibrations.py</code>)</b></summary>

```mermaid
flowchart TD
    B["Converged band<br/>and refined TS"] --> DG["Bonds of the relaxed ends vs. the SMILES:<br/>barrier / barrierless / unbound / rearranged"]
    B --> QC["Band checks: convergence, wells, intermediates,<br/>spin changes; no interior maximum → Ea = max(dE, 0)"]
    B --> TSC{"Refined TS has one imaginary<br/>mode and connects the ends?"}
    TSC -->|"yes"| EA1["Ea from the saddle point"]
    TSC -->|"no"| EA2["Ea from the NEB's highest image"]
    DG --> FQ["Frequencies of every molecule and the TS:<br/>an imaginary mode in a molecule → not sane"]
    QC --> FQ
    EA1 --> FQ
    EA2 --> FQ
    FQ --> BEST["Best pathways: lowest Ea and those within --ea-tol,<br/>sane ones first"]
    BEST --> OUT["Database: pair entry and compounds;<br/>bands in trajectories.json"]
```

</details>

### Calculators

Choose the calculator for relaxations and NEBs with `--model` (see `arcskin/calculators.py`):

| `--model` | method | install |
| --- | --- | --- |
| `aimnet2nse` (default), `aimnet2` | AIMNet2 | included |
| `gfn2-xtb`, `gfn1-xtb` | spin-polarised xTB | `pip install ".[xtb]"` |
| `skala-1.1`, `skala-1.1/def2-svp` | [Skala](https://github.com/microsoft/skala) DFT, optional `/basis` (default def2-tzvp) | `pip install ".[skala]"` |
| `pyscf:b3lyp-d3bj/def2-svp`, `pyscf:r2scan/def2-svp`, ... | any standard functional in [PySCF](https://pyscf.org), optional `-d3bj` / `-d3zero` dispersion ([simple-dftd3](https://github.com/dftd3/simple-dftd3)) and `/basis` | as Skala |
| `module:function` | any other ASE calculator, as returned by that function or class, e.g. `mace.calculators:mace_off` | |

Skala runs on the CPU only on a Mac (its GPU route needs CUDA). Standard functionals are much faster: an energy and forces for SO3 + H2O (def2-svp) take ~2–3 s with B3LYP-D3BJ, PBE0-D3BJ or ωB97X-D3BJ and ~4–6 s with r2SCAN; avoid VV10 functionals such as ωB97X-V (~2 min).

DFT is slow, so start with a pair that has already been run and redo its NEBs only:

```
arcskin neb "O=S(=O)=O" "O" --all --model skala-1.1/def2-svp --n-images 5 --no-freq
```

This replaces the NEB results stored for that pair; use a copy of the database (`--db`) to keep both.

To screen with AIMNet2 and refine with DFT, keep the AIMNet2 results and recompute only the usable steps' barriers (Ea ≤ `--max-ea`) with `arcskin refine`:

```
arcskin refine --list                                         # the steps, and any results so far
arcskin refine --network "2 [N]=O + O=O -> 2 [O]N=O"          # only the steps of the mechanism network found
arcskin refine -v                                             # all of them (PBE0-D3BJ/def2-SVP, then def2-TZVP single points); print every optimizer step (-vv: also every SCF cycle)
arcskin refine --sp-model none --ids 0 2                      # these steps, without the def2-TZVP single points
arcskin refine --model skala-1.1 --ids 0                      # or Skala
```

Its table puts each step's Ea and dE from both models side by side (from the reactant complex). Below the table are the mean and largest difference in Ea and how well the two models agree on the ordering of the barriers (rank correlation). Steps with radicals use the lower of the band's two spin states at each point. For each step, `--model` relaxes both ends, reruns the NEB starting from the AIMNet2 band (climbing image, loose `--fmax` 0.1) and logs its Ea and dE. Sella then optimises the band's highest image to the saddle point and checks it with that method's Hessian and a relaxation either way (`--no-refine-ts` skips this and keeps the NEB's Ea). The NEB's images (`--n-images`, default 7; the AIMNet2 band is resampled to this many) are computed in parallel, one process each with an even share of the CPU cores. `--n-images`, `--fmax`, `--neb-steps`, `--ts-fmax` and `--ts-steps` control the two searches. Finally `--sp-model` (default `pyscf:pbe0-d3bj/def2-tzvp`) computes single points at the two ends and the transition state, which give the reported Ea and dE: nearly the larger basis's accuracy for three more calculations per step. That is many DFT gradients per step, so pick steps with `--ids` or `--containing`. Results go in the database's `refined` table; finished steps are skipped unless you pass `--redo`. With `--network`, steps the mechanism uses in reverse are shown that way round (Ea from the product end, −dE), and a second table gives the mechanism's rate-limiting step, apparent barrier and largest climb for both models; the refined ones are stored with the mechanism in the `networks` table.

### Figures

`arcskin network` ends by writing four figures next to its log (`--no-plot` turns this off); `arcskin plot` draws them again from the database at any time:

```
arcskin plot "2 [N]=O + O=O -> 2 [O]N=O" --max-ea 1.0 --format pdf
```

A step can occur during the reaction if all its reactants can be in the flask at some point, starting from the reaction's reactants and using the usable steps. Steps from other searches in the same database, such as NO2 chemistry when plotting 2 O3 -> 3 O2, are left out.

| file | shows |
| --- | --- |
| `<reaction>_profile.png` | energy profile of the mechanism found: a bar per flask state, with what is in the flask drawn above it, and a curve per step to the next one, peaking at the transition state (marked ‡ with its Ea) if the step has a barrier, and an arrow for the overall barrier: the largest climb from any level up to a later peak; refined barriers from `arcskin refine` as a second line |
| `<reaction>_routes.png` | the same, with every other route from the reactants to the products that the usable steps allow in grey behind it (up to two steps longer than the mechanism) |
| `<reaction>_network.png` | every species (as a structure drawing; the reactants framed orange, the products green) and step that can occur during the reaction, connected to the mechanism, arrows coloured and labelled by Ea; the mechanism thick, steps the search can't use (Ea > `--max-ea`, failed checks) dashed grey (`--usable-only` leaves them out) |
| `<reaction>_barriers.png` | Ea of every usable step that can occur during the reaction, screening model next to refined |

### Energies reported

All in eV.

| | |
| --- | --- |
| `Ea`, `dE` | electronic energies along the NEB, from the packed reactant complex. `Ea` is that of the saddle point refined with [Sella](https://github.com/zadorlab/sella), if it has one imaginary mode and connects the two ends (else the NEB's highest image); `--no-refine-ts` turns this off |
| `Ea(sep)` | the same barrier from the separated reactants |
| rate-limiting step | of a mechanism: its step with the highest `Ea` |
| apparent barrier | of a mechanism: its highest point relative to the starting flask (earlier steps' `dE` plus that step's `Ea`) |
| largest climb | of a mechanism: the largest climb from any flask state to a later peak (the energetic span); larger than the apparent barrier when the route first falls into a deep intermediate ([Kozuch & Shaik](https://doi.org/10.1021/ar1000956), without the catalytic-cycle term) |

The network search chooses steps by `Ea`.

### Troubleshooting

**`ImportError: cannot import name 'Tensor' from 'torch' (unknown location)`**

Python found a folder called `torch` that isn't a working PyTorch. To see which, run this from the folder where `arcskin` failed:

```
python -c "import torch; print(torch.__file__, torch.__version__)"
pip list | grep -i torch
conda list | grep -i torch
```

- If it fails only in that folder, there is a `torch` folder there: run `arcskin` from somewhere else.
- If it fails everywhere and both `pip list` and `conda list` show torch, pip and conda have both installed PyTorch into the environment (`pip install skala` can do this). Remove the pip copy and reinstall the conda one:

  ```
  pip uninstall -y torch
  conda install -c conda-forge --force-reinstall pytorch
  ```

In a conda environment, install Skala without letting pip replace PyTorch, then check that AIMNet2 still loads (on Linux, replace the `dftd3` requirement with `pyscf-dispersion>=1.5`):

```
pip install skala --no-deps
pip install e3nn huggingface_hub opt_einsum_fx "pyscf>=2.11,<2.15" "dftd3>=1.2.1,<1.3"
python -c "from aimnet.calculators import AIMNet2ASE; print('ok')"
```

**PySCF runs on one core on a Mac (`OpenMP is not available`)**

PySCF from pip is built without OpenMP on macOS, so each DFT calculation (Skala or `pyscf:`) uses a single core. Replace it with conda-forge's build, which has OpenMP:

```
pip uninstall -y pyscf
conda install -c conda-forge "pyscf>=2.11,<2.15"
python -c "from pyscf import lib; print(lib.num_threads())"   # > 1
```
