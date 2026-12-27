# Nominal precision, stability, and predictive transfer in critical-exponent analysis of layered magnets

**Version 1.0 release candidate.** Cross-platform validation is pending. This snapshot may change before archival publication. The software DOI is reserved and will become active when the archive is published.

This repository contains the reproducibility package for the analysis by Rodolfo Martín Villanueva. It tests how estimates change with the field window and how well a fit predicts magnetization in another field band.

## Start here

Open the [installation and reproduction guide](package/README.md). Work inside the package directory with Python 3.14 and the pinned dependencies. Run the quick check before the full analysis. The supplemental multi-start analysis has its own [instructions](package/s25/README.md).

The experimental input is a transformed subset of [Ul Ain et al.](https://doi.org/10.5281/zenodo.19040387). See [sources and transformations](package/THIRD_PARTY.md). The [MIT license](package/LICENSE) covers original software. [Data licensing](package/DATA_LICENSE.md) distinguishes original tables from third-party data.
