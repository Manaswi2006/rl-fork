# Reports: Task 1 and Task 2

- [`CoRe_Task1_Task2_Report.pdf`](CoRe_Task1_Task2_Report.pdf) (51 pages): the CoRe paper explained step by step with
  every equation (Sections 2–4), our reproduction of it (Task 1: why, setup, all results, why they differ; Sections 5–8),
  and our planning + RL method with all its results (Task 2; Sections 9–10).
- [`latex/`](latex): the LaTeX source. `main.tex` includes `sections/*.tex`; figures are in `figures/` and are rebuilt
  from the run logs in `../task1_core_reproduction/results/` with `python make_figures.py`. Compiles with `pdflatex`,
  `xelatex` or `tectonic` (packages: tcolorbox, tikz, algorithmicx, booktabs).
