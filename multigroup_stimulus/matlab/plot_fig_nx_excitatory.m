function plot_fig_nx_excitatory(S)
%PLOT_FIG_NX_EXCITATORY  The four networkx metrics, excitatory-only graphs, without the single-group network.
%   The metrics are computed by networkx (python/compute_nx_metrics.py); this function only reads and plots them.
if nargin < 1, S = mg_settings(); end
D0 = mg_paths(S);
stems = {fullfile(D0.authors, 'authors'), fullfile(D0.derived, 'initial'), fullfile(D0.derived, 'multi_trained')};
names = {'Litwin-Kumar and Doiron', 'untrained', 'multigroup'};
ticks = {'Litwin-Kumar\newlineand Doiron', 'untrained', 'multigroup'};
col = [0.133 0.133 0.133; 0.549 0.549 0.549; 0.902 0.624 0]; style = {'--', '-', '-'};
have = cellfun(@(s) exist([s '_metrics.json'], 'file') > 0, stems);          % the authors' network is optional
stems = stems(have); names = names(have); ticks = ticks(have); col = col(have, :); style = style(have);
n = numel(stems);
D = cellfun(@(s) jsondecode(fileread([s '_metrics.json'])), stems, 'UniformOutput', false);
B = cellfun(@(s) readmatrix([s '_betweenness.csv']), stems, 'UniformOutput', false);
f = figure('Position', [50 50 1100 800], 'Color', 'w'); tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
d = D{n};
title(tl, sprintf('Excitatory only (%d neurons): strongest %g%% of connections, one seed', d.nodes, 100 * d.density));
fields = {'average_clustering', 'average_shortest_path_length'}; fmt = {'%.3f', '%.2f'};
for q = 1:2
    ax = nexttile(tl); hold(ax, 'on'); v = cellfun(@(d) d.(fields{q}), D);
    for i = 1:n
        bar(ax, i, v(i), 0.6, 'FaceColor', col(i, :), 'EdgeColor', 'none');
        text(ax, i, v(i), sprintf(fmt{q}, v(i)), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
    end
    set(ax, 'XTick', 1:n, 'XTickLabel', ticks); xlim(ax, [0.4 n + 0.6]); ylim(ax, [0 1.12 * max(v)]);
    title(ax, ['nx.' fields{q}], 'Interpreter', 'none');
end
% shortest path length distribution, all ordered pairs
lengths = cellfun(@(d) cellfun(@(f) str2double(f(2:end)), fieldnames(d.path_length_histogram)), D, 'UniformOutput', false);
Lmax = max(cellfun(@max, lengths));                    % jsondecode prefixes numeric keys with x
Y = zeros(Lmax + 1, n);                                % lengths 1..Lmax, then unreachable
for i = 1:n
    d = D{i}; total = d.nodes * (d.nodes - 1);
    for L = lengths{i}', Y(L, i) = 100 * d.path_length_histogram.(sprintf('x%d', L)) / total; end
    Y(end, i) = 100 * d.unreachable_pairs / total;
end
ax = nexttile(tl); h = bar(ax, 1:Lmax+1, Y, 0.85, 'grouped', 'EdgeColor', 'none');
for i = 1:n, h(i).FaceColor = col(i, :); end
set(ax, 'XTick', 1:Lmax+1, 'XTickLabel', [arrayfun(@num2str, 1:Lmax, 'UniformOutput', false), {'unreachable'}]);
xtickangle(ax, 0);
legend(ax, names, 'Box', 'off'); title(ax, 'Shortest path length distribution'); xlabel(ax, 'Path length'); ylabel(ax, 'Ordered neuron pairs (%)'); box(ax, 'off');
% betweenness: fraction of neurons at or above each value
ax = nexttile(tl); hold(ax, 'on');
for i = 1:n
    b = sort(B{i}); m = numel(b); y = 1 - (0:m-1)' / m; pos = b > 0;
    plot(ax, b(pos), y(pos), style{i}, 'Color', col(i, :), 'LineWidth', 2);
end
set(ax, 'XScale', 'log', 'YScale', 'log'); xlim(ax, [1e-5 max(4e-2, 1.5 * max(cellfun(@max, B)))]);
legend(ax, names, 'Box', 'off', 'Location', 'southwest'); title(ax, 'nx.betweenness_centrality', 'Interpreter', 'none');
xlabel(ax, 'Betweenness (normalized)'); ylabel(ax, 'Fraction of neurons at or above');
exportgraphics(f, fullfile(D0.fig, 'fig_multigroup_nx_excitatory.png'), 'Resolution', 160);
end
