# Scaled_cPIKAN
Code base for our paper published in JCP (2025)
https://doi.org/10.1016/j.jcp.2025.114116

## Учебный ноутбук: установка и запуск с нуля

[Инструкция для Windows, Linux и macOS](notebooks/README.md) — отдельное CPU-окружение, JupyterLab или VS Code, без окружения автора.

[Открыть практикум с сохранёнными графиками](notebooks/diffusion_geometry_playground.ipynb).

## Diffusion experiments (M=6)

- [Adam baseline and live learning curves](ADAM_WSL.md)
- [Adaptive lazy Newton tuning, live dashboard, resume and result artifact](TUNING_WSL.md)

The Newton optimizer is included in this repository; it does not import the
old l0l1-hessian project. Its existing Python environment can be reused on WSL.
Small CPU checks: `python -m unittest discover -s tests -v`.
