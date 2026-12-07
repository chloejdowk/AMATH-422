function plot_all(S)
%PLOT_ALL  All figures of one experiment into figures/<experiment>/matlab/. Windows stay open.
%   The network-metrics figure needs python/compute_nx_metrics.py to have been run first; the authors' figure
%   needs simulate_authors and their trained.h5. Each is skipped with a message if its input is missing.
if nargin < 1, S = mg_settings(); end
D = mg_paths(S);
export_for_python(S);
plot_fig_multigroup_weights(S);
plot_fig_assembly_formation(S, 'multi');
if exist(fullfile(D.authors, 'spontaneous.mat'), 'file') && exist(S.trained_h5, 'file')
    plot_fig_assembly_formation(S, 'authors');
else
    fprintf('skipped the authors'' figure (optional): needs trained.h5 and simulate_authors, see README\n');
end
if exist(fullfile(D.derived, 'multi_trained_metrics.json'), 'file')
    plot_fig_nx_excitatory(S);
else
    fprintf('skipped the network metrics figure: run python/compute_nx_metrics.py first\n');
end
fprintf('figures are in %s\n', D.fig);
end
