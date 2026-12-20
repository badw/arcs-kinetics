<div id="toc">
<img src="./static/ARCS-Kinetics_Logo.png" width="200" align="left" alt="ARC-Kinetics Logo"> 


  <ul style="list-style: none">
    <summary>
      <h2> <pre>ARCS-Kinetics - Automated Reactions for CO<sub>2</sub> Storage </pre> </h2>
      <h3> <pre> (with Kinetics) </pre></h3>
    </summary>
  </ul>
</div>

Version 0.1.0

! currently a working sandbox 

### Installation

```
git clone https://github.com/badw/arcs-kinetics.git
cd arcs-kinetics
pip install . 
```

### Calculators

Choose the calculator for relaxations and NEBs with `--model` (see `arcskin/calculators.py`):

| `--model` | method | install |
| --- | --- | --- |
| `aimnet2nse` (default), `aimnet2` | AIMNet2 | included |
| `gfn2-xtb`, `gfn1-xtb` | spin-polarised xTB | `pip install ".[xtb]"` |
| `skala-1.1`, `skala-1.1/def2-svp` | [Skala](https://github.com/microsoft/skala) DFT, optional `/basis` (default def2-tzvp) | `pip install ".[skala]"` |
| `module:function` | any other ASE calculator, as returned by that function or class, e.g. `mace.calculators:mace_off` | |

DFT is slow, so start with a pair that has already been run and redo its NEBs only:

```
arcskin neb "O=S(=O)=O" "O" --all --model skala-1.1/def2-svp --n-images 5 --no-freq
```

This replaces the NEB results stored for that pair; use a copy of the database (`--db`) to keep both.

### Energies reported

All in eV.

| | |
| --- | --- |
| `Ea`, `dE` | electronic energies along the NEB, from the packed reactant complex. `Ea` is that of the saddle point refined with [Sella](https://github.com/zadorlab/sella), if it has one imaginary mode and connects the two ends (else the NEB's highest image); `--no-refine-ts` turns this off |
| `Ea(sep)` | the same barrier from the separated reactants |
| `Ga`, `dG` | free energies at `--gibbs-temperature` (298.15 K) and 1 bar, from the separated reactants (ideal gas, quasi-harmonic) |

The network search chooses steps by `Ea`; `Ga` and `dG` are reported alongside.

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
