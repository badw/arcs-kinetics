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
