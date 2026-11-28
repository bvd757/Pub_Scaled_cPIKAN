# Scaled_cPIKAN
Code base for our paper published in JCP (2025)
https://doi.org/10.1016/j.jcp.2025.114116

## Diffusion experiments (M=6)

- [Adam baseline and live learning curves](ADAM_WSL.md)
- [Adaptive lazy Newton tuning, live dashboard, resume and result artifact](TUNING_WSL.md)

The Newton optimizer is included in this repository; it does not import the
old l0l1-hessian project. Its existing Python environment can be reused on WSL.
Small CPU checks: `python -m unittest discover -s tests -v`.
