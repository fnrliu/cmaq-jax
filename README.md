# CMAQ-JAX

CMAQ-JAX is an open-source, differentiable version of the U.S. EPA [Community Multiscale Air Quality (CMAQ) model](https://github.com/USEPA/CMAQ) v6.0, written in Python with JAX. It runs on a single NVIDIA GPU or on a CPU.

It can run:

- Forward simulations of gases and aerosols
- First-order sensitivities (DDM and adjoint)
- Second-order sensitivities (HDDM and Hessian-vector products)

CMAQ-JAX is an independent project and is not an EPA product.

## Current Version

The latest release is v1.1.1. It has been compared with EPA's CMAQ v6.0 for the 48-hour 12SE1 benchmark using the `cb6r5_ae7_aq` mechanism. Other domains, seasons and mechanisms have had less testing. See the [evaluation](docs/EVALUATION_12SE1.md) and the [changelog](CHANGELOG.md).

## Getting CMAQ-JAX

```bash
git clone https://github.com/fnrliu/cmaq-jax.git
cd cmaq-jax
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

This installs the CPU version. For NVIDIA GPUs, Google Colab and a first run, see the [User Guide](docs/USER_GUIDE.md).

## Repository Guide

- **configs:** run settings
- **docs:** documentation and results
- **notebooks:** Google Colab examples
- **runs:** scripts that reproduce the benchmark runs
- **scripts:** preprocessing, running and evaluation
- **src:** model code
- **tests:** test suite
- **tools:** comparisons with the CMAQ Fortran code

## Documentation

- [User Guide](docs/USER_GUIDE.md)
- [Evaluation against CMAQ v6.0](docs/EVALUATION_12SE1.md)
- [Sensitivity example: Atlanta ozone](docs/SENSITIVITY_ATLANTA.md)
- [Technical details](docs/TECHNICAL_DETAILS.md)
- [Differences from CMAQ](docs/CMAQ_PARITY_OVERVIEW.md)

## Support

Please report problems and ask questions on [GitHub Issues](https://github.com/fnrliu/cmaq-jax/issues).

## Citation

If you use CMAQ-JAX in your research, please cite it using [CITATION.cff](CITATION.cff) or:

```bibtex
@software{liu2026cmaqjax,
  author       = {Liu, Jiachen},
  title        = {{CMAQ-JAX}: Differentiable 3D GPU-Native Atmospheric Chemical Transport Model in JAX},
  version      = {1.1.1},
  year         = {2026},
  url          = {https://github.com/fnrliu/cmaq-jax},
  license      = {MIT}
}
```

## License

CMAQ-JAX is released under the [MIT License](LICENSE) (Copyright © 2026 Jiachen Liu). It is an independent implementation of the science in EPA's CMAQ v6.0 and includes selected unmodified CMAQ mechanism and lookup tables under their own MIT License. See the [third-party notices](THIRD_PARTY_NOTICES.md).

Development of CMAQ-JAX was assisted by Google Gemini and Anthropic Claude. The author is responsible for the code and results.
