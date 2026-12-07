"""All figures of one experiment into figures/<experiment>/python/. Needs MATLAB training first."""
import plot_fig_assembly_formation
import plot_fig_multigroup_weights
import plot_fig_nx_excitatory
from mg_io import Experiment, command_line

name = command_line(__doc__).parse_args().experiment
exp = Experiment(name)
plot_fig_multigroup_weights.main(name)
plot_fig_assembly_formation.main(name)
if (exp.derived / "multi_trained_metrics.json").exists():
    plot_fig_nx_excitatory.main(name)
else:
    print("skipped the network metrics figure: run compute_nx_metrics.py first")
print("figures are in", exp.fig)
