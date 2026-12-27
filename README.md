# Nominal precision, stability, and predictive transfer in critical-exponent analysis of layered magnets

**Version 1.0** · [Software archive on Zenodo](https://doi.org/10.5281/zenodo.25671319)

The [cross-platform validation](https://github.com/RodolfoVillanueva/critical-exponent-reproducibility/actions/runs/52045840430) passed on Windows, Linux, and macOS. The archived ZIP contains the contents of the `package/` directory. The repository also includes the validation workflow and its supporting tools.

To verify the downloaded archive, compare its SHA-256 digest with `3c9320f15f4678185f03cc351ae058070fcedc2a052d1451225faa91da6df720`.

This repository contains the reproducibility package for the analysis by Rodolfo Martín Villanueva. It tests how estimates change with the field window and how well a fit predicts magnetization in another field band.

## Start here

Open the [installation and reproduction guide](package/README.md). Work inside the package directory with Python 3.14 and the pinned dependencies. Run the quick check before the full analysis. The supplemental multi-start analysis has its own [instructions](package/s25/README.md).

The experimental input is a transformed subset of [Ul Ain et al.](https://doi.org/10.5281/zenodo.19040387). See [sources and transformations](package/THIRD_PARTY.md). The [MIT license](package/LICENSE) covers original software. [Data licensing](package/DATA_LICENSE.md) distinguishes original tables from third-party data.
