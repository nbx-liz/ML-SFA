# Tutorial notebooks

Read them in order, or pick the question you have. All data are simulated, and
all outputs are stored, so you can read them without running anything.

| Notebook | Question it answers | Extra | Run time |
|---|---|---|---|
| [1. Quick start](01_quick_start.ipynb) | How do I estimate the efficiency of firms and read the result? | none | seconds |
| [2. Production with your own data frame](02_production_dataframe.ipynb) | How do I get from a table in levels to a report per firm? | none | seconds |
| [3. Cost frontier](03_cost_frontier.ipynb) | How much cost could be saved? | none | seconds |
| [4. Frontier and distribution](04_choose_frontier_distribution.ipynb) | Which specification, and how much depends on it? | none | seconds |
| [5. Is there inefficiency?](05_is_there_inefficiency.ipynb) | Can I trust the test, and why is `sigma_u` sometimes zero? | none | under 1 minute |
| [6. Neural network frontier](06_neural_network_frontier.ipynb) | What if the frontier bends in unknown ways? | `nn` | under 1 minute |
| [7. BART with credible intervals](07_bart_intervals.ipynb) | How uncertain is each efficiency? | `bart` | under 1 minute, reduced settings |
| [8. Compare models by simulation](08_compare_by_simulation.ipynb) | Which model is best for data like mine? | none | under 1 minute |

The run times are for one processor core. Notebooks 6 and 7 use reduced
settings to stay short, and say what the defaults are.

To run them, install the package with the extras you need, Matplotlib and a
notebook program, for example:

```bash
pip install "ml-sfa[nn,bart]" matplotlib jupyterlab
```

See also the [user guide](../docs/guide.md), the [FAQ](../docs/faq.md) and
[which model should I use?](../docs/benchmarks.md).
