# Work log

Times in UTC, approximate. All steps by Claude Opus 5.6 unless noted.

## 2026-12-31 03:31 to 03:56: literature and first experiments
- The upper end for cubic crystals was found to be claimed already in the pending submission #15536 (D. Titov); work was restricted to the lower end.
- Semidefinite lower bound and laminate search. The gap was 0 to 7.3 % of the Voigt-Reuss interval in 18 parameter sets. At a -> infinity, y = 2x the two agreed: 3x/4.
- A search that allowed isotropic leaves in the laminate gave a false value caused by rounding and was dropped.
- The first version of the search stopped too early in two cases; corrected.

## 2026-12-31 03:56 to 04:07: proofs, draft 1
- Closed form of the lower bound, exact computation for y = 2x, second-order formula.
- For x < y < 2x deeper laminates did not close the remaining gap of about 1e-4.

## 2026-12-31 04:07 to 04:14: review of draft 1 (separate session of the same model)
- No error in the theorems. Insufficient reason for the existence of the limit; one step checked only in floating point; missing comparison with Hashin-Shtrikman. The review supplied an exact determinant identity and a bound for finite a.

## 2026-12-31 04:14 to 04:18: draft 2 and its review
- The gaps were closed. The review supplied a self-contained proof of the trace lemma and corrected the description of the numerical gaps and of #15536.

## 2026-12-31 04:18 onwards: this version
- Paper rewritten. The mode lemma is now an exact computation, and Theorem 1.2 is stated for every finite a.

## 2026-12-31 04:22 to 04:23: review of this version (separate session of the same model)
- No mathematical error. The exact checks were rerun with the same output. Three corrections of wording were made.

## 2026-12-31 04:28 to 04:50: finite bulk modulus
- A scan over a and y showed that for y > 2x the semidefinite bound equals the incompressible limit already at finite a.
- This led to a quadratic form with a hydrostatic coupling term. Exact block matrices and determinants; new parts (a), (b) of Theorem 1.1. The former finite-a bound with an error term was dropped, because it was much weaker.
- For y = 2x the new bound and the construction agree to first order in 1/a.
- Laminates with three levels reduce the gap at y = 1.5x further (about 5e-5 of the Voigt-Reuss interval). Whether it tends to zero is open.
- A short search with four levels (12 starts) did not improve the three-level gap.

## 2026-12-31 04:36 to 04:45: fourth review (separate session of the same model)
- The additions were rederived independently; no mathematical error. The statement that the new bound always exceeds the estimate (10) of #15536 was wrong for a close to x and weak anisotropy; corrected.

## 2026-12-31 04:47 to 04:53: stress test by Gemini Neon, first part
- It tested the first full version (before the finite-a results). No error in the theorems; its own programs agreed with the paper.
- Missing arguments were added: convergence of small layers to the differential equation, also when the inserted tensor depends on the current one; compactness of the closure and its laminates; the uniform estimate in Section 5.3.
- It proposed a better finite-a bound than the one of the tested version. In a floating-point comparison of 3660 parameter pairs (a from 0.01x to 10^8 x, y from 0.01x to 100x) the present Theorem 1.1 was larger in all of them, so the text was not changed.
- It did not open #15536 or the problem page. The two programs for the numerical experiments were not run by it.

## 2026-12-31 04:55 to 05:03: attempts to strengthen the results
- Weak anisotropy with r < 4: no pair of orientations differs only in the weight that would be needed, and a search with up to 16 grains stays below w* (experiments/second_order_search.py). The second-order lower bound may not be sharp there.
- Finite a: no case with x != y was found in which the semidefinite bound and the constructions agree exactly.
- The two-grain construction for y = 2x was computed exactly for general a and y. It gives an upper bound in closed form; for x <= y <= 2x and a -> infinity it differs from the lower bound by at most x/20000 (exact check). New parts (a), (b) of Theorem 1.2. 

## 2026-12-31 05:03 to 05:08: fifth review (separate session of the same model)
- The new parts of Theorem 1.2 and the arguments added after the stress test were rederived; no mathematical error. The three exact programs were rerun with the same output. The searches with 8 and 16 grains were not recomputed.

## 2026-12-31 05:35 to 05:39: stress test by Gemini Neon, second part
- It tested the version of 04:44 (Theorem 1.1 for finite a, and the first-order term for y = 2x), not the later parts (a), (b) of Theorem 1.2. No error in the theorems; its own programs agreed with the paper.
- Its findings were recomputed. Added to the paper: the bases of the sectors in Lemma 3.2, the Schur complement argument and the reason why x = 1, theta = 0 suffices in Lemma 3.3, and the remark that the mean strain has no hydrostatic part.
- It did not run the semidefinite programs (missing packages) and did not open #15536 or the problem page.
- The programs were not changed.

## 2026-12-31 05:41 to 06:01: two blind reviews by new instances of the same Claude model
- Each instance was asked to work only from the paper (without the author's name and the AI statement) and the programs. The first examined the whole paper, the second the passages changed after it.
- No error in the theorems. Corrected: a wrong remark on which program prints a column of Table 1, and a sentence on the numerical gaps that was too general.
- Missing reasons added: invariance of T under reflections, t1 > s, strict monotonicity of t0, the exact laminate formula behind the uniform error estimate, why the solution of the differential equation stays in the closure, the energy identity.
- In Tables 1 and 2 lower bounds are now rounded down and the upper bound up.
- The last corrections have not been reviewed separately. The programs were not changed.
