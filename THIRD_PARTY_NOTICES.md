# Third-Party Notices

## U.S. EPA CMAQ v6.0

CMAQ-JAX is an independent Python/JAX re-implementation of the core science
processes of the U.S. Environmental Protection Agency (EPA) Community
Multiscale Air Quality (CMAQ) Modeling System v6.0
(<https://github.com/USEPA/CMAQ>).

To enable standalone execution without cloning the upstream Fortran repository,
this package bundles unmodified mechanism definitions, photolysis tables,
deposition parameterizations, and biogenic speciation tables from EPA CMAQ v6.0
under `src/cmaq_jax/data/`:

- `src/cmaq_jax/data/MECHS/cb6r5_ae7_aq/`
- `src/cmaq_jax/data/MECHS/cracmm2/`
- `src/cmaq_jax/data/MECHS/cracmm3/`
- `src/cmaq_jax/data/biog/beis4/gspro_biogenics.txt`
- `src/cmaq_jax/data/cloud/acm_ae6/hlconst.F`
- `src/cmaq_jax/data/depv/depv/CMAQ_Control_STAGE.nml`
- `src/cmaq_jax/data/depv/depv/DEPVVARS.F`
- `src/cmaq_jax/data/phot/inline/PHOT_OPTICS.dat`
- `src/cmaq_jax/data/phot/inline/omi_cmaq_2005through2024_27x27.dat.gz` (gzip-compressed `omi_cmaq_2005through2024_27x27.dat`)
- `src/cmaq_jax/data/vdiff/acm2/ASX_DATA_MOD.F`

These upstream files are distributed under the MIT License:

> MIT License
>
> Copyright (c) 2025 U.S. Federal Government (in countries where recognized)
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
