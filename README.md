# ERSEM invariant research

Independent reproducible scientific correctness research. This is not an upstream fork.

## ERSEM-11: sediment interface ordering

**Status:** hypothesis under native qualification; no proposed upstream fix or confirmed severity.

Pinned source revisions:
- ERSEM: `553dca844e037db252de88e97f2188ba92e92c4e`
- FABM: `2926fb6a2b3471036d893f78ea8e76cb1f278619`

The oxygenated and oxidized sediment interfaces (D1m, D2m) are evolved by separate dissolved matter models. Their difference is consumed as the second layer thickness. The invariant to investigate is 0 <= D1m <= D2m <= total sediment depth. Independent scalar calculations suggest a possible crossing, but are not evidence that the coupled native model reaches it.

The GitHub Actions matrix builds upstream PyFABM/ERSEM and evaluates native tendencies in three upstream configurations, with unforced and controlled oxygen/nitrate forcing, two explicit time steps, and unchanged official initial sediment depths. DVM components are omitted as in the upstream 0-D tutorial. Controlled experiments are not field hindcasts. Output JSON records actual geometry violations, other invalid states, initialization errors and time series separately; a successful workflow is not a passing scientific result.

## Qualification gates

Require a native reproduction from ordered initial conditions, distinguish numerical integration artifacts from an outward-pointing native vector field at the physical boundary, reproduce under representative environmental forcing, quantify nitrogen and sediment exchange consequences, check prior work, and only then investigate a minimal root-level correction with baseline RED and candidate GREEN. No upstream issue or PR is part of this research.

[Actions](https://github.com/Johnny-Kao/ersem-invariant-research/actions/workflows/ersem11.yml)
