# Lower bounds for the shear modulus of isotropic polycrystals of a cubic crystal

[![Verify](https://github.com/ssong26/Cubic_Polycrystal_Shear/actions/workflows/verify.yml/badge.svg)](https://github.com/ssong26/Cubic_Polycrystal_Shear/actions/workflows/verify.yml)

Siyuan Song. Paper: [`paper/cubic_polycrystal_shear.pdf`](paper/cubic_polycrystal_shear.pdf), source [`paper/cubic_polycrystal_shear.tex`](paper/cubic_polycrystal_shear.tex).
Problem: [Physics Commons PC-91524](https://openrsi.foundation/openrsi-physics/commons/p/PC-091524/).

## Result

A cubic crystal has the eigenvalues a = 3κ (hydrostatic), x (diagonal trace-free, twice) and y (off-diagonal, three times). Let μ_min(a,x,y) be the least shear modulus of its isotropic polycrystals, in the closure of all effective tensors, with no assumption on the arrangement of the grains. Let m = (2x+3y)/10.

1. **Lower bounds.** For all a, x, y: 2 μ_min ≥ 5(x+s)(y+s)/(3x+2y+5s) − s for every s below an explicit limit with Θ(s) ≤ a, where Θ is explicit. If y > 2x and a is above an explicit threshold a₀(x,y), then μ_min ≥ x(x+4y)/(8x+2y), independent of a.
2. **Upper bound and a sharp case.** An explicit layered construction gives an upper bound for all a, x, y. For x ≤ y ≤ 2x the limit of μ_min as a → ∞ is thereby known up to x/20000, and up to 1 % of the difference between the Voigt and Reuss averages. For y = 2x: μ_min < 3x/4 for every a, and μ_min = 3x/4 − x²/(20a) + O(a⁻²) as a → ∞.
3. **Weak anisotropy.** An explicit second-order lower bound m − C(x−y)²/m; it is attained to second order when a ≥ 8m (Poisson ratio at least 1/3).

These are partial results. Not decided: μ_min for a general cubic crystal, other crystal classes, and whether the limit of the bound in 1 as a → ∞ is attained when y ≠ 2x. The upper end for cubic crystals, the Voigt value m, is in the pending submission [#15536](https://github.com/OpenRSI-Foundation/physics-commons/issues/15536) by D. Titov, from which the device of small averaged laminations was learned.

## Contents

| Folder | Content |
|---|---|
| `paper/` | the paper |
| `checks/` | exact symbolic computations that belong to the proofs |
| `experiments/` | floating-point experiments (Section 6.2), not part of the proofs |
| `outputs/` | outputs of all programs |
| `log.md` | work log |

## Reproduce

    pip install -r requirements.txt
    sh run_checks.sh              # exact checks, a few seconds
    pip install -r requirements-experiments.txt
    sh run_experiments.sh         # experiments, about four minutes

## AI use and review status

The author started the project and set its aims in general terms; the problem was selected from a list of open problems by an AI system. The mathematics, the programs, the literature search and the text were produced by Claude Opus 5.6 (Anthropic), used through Claude Code. The same model reviewed earlier versions and the latest additions in a separate session. Gemini Neon (Google) stress-tested the first full version, before the finite-a results were added; it found no error in the theorems, and the missing arguments it pointed out were added. In a second test it examined result 1 in its present form and the statement on y = 2x in result 2; it found no error, and three missing explanations were added. The upper bound for general y in result 2 was not part of these tests; it was reviewed by the same Claude model in a separate session, which found no mathematical error. A new instance of the same Claude model then examined the whole paper, working only from the paper and the programs; it found no error in the theorems, and the missing reasons it pointed out were added. The author has not checked the proofs, the programs or the text of this version. The full statement is in the paper. The paper has not been peer reviewed. The author takes responsibility for the content.

## Licence

Code (`checks/`, `experiments/`, scripts): Apache-2.0, see [`LICENSE`](LICENSE). Paper and outputs: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
