function plot_fig_multigroup_weights(S)
%PLOT_FIG_MULTIGROUP_WEIGHTS  Stimulus design, assembly-to-assembly weights, inhibitory input and weight growth.
if nargin < 1, S = mg_settings(); end
D = mg_paths(S);
cS = [0 0.447 0.698]; cM = [0.902 0.624 0]; cX = [0 0.620 0.451];
load_run = @(n) load(fullfile(D.results, n, 'final.mat'), 'W_trained', 'pop', 'combos', 'acc', 'P');
Fm = load_run('multi'); Fc = load_run('single');
has_matched = exist(fullfile(D.results, 'matched', 'final.mat'), 'file') > 0;
if has_matched, Fx = load_run('matched'); else, Fx = Fm; end
P = Fm.P; Ne = P.Ne; Np = P.Npop; last = Ne - (P.quirk_julia ~= 0);      % neuron Ne is excluded when the quirk is on
pop = Fm.pop; combos = Fm.combos; nc = size(combos, 1);
assert(isequal(pop, Fc.pop) && isequal(pop, Fx.pop), 'runs must share assemblies (same seed)');
M = zeros(Np, nc); for i = 1:nc, g = combos(i, combos(i, :) > 0); M(g, i) = 1; end      % assembly x combination
CO = M * M'; CO(1:Np+1:end) = 0;                                                        % co-stimulation count per pair
mem = arrayfun(@(p) pop(p, pop(p, :) > 0 & pop(p, :) <= last), 1:Np, 'UniformOutput', false);
Wm = pairmean(Fm.W_trained, mem, Np); Wc = pairmean(Fc.W_trained, mem, Np);
iu = find(~eye(Np)); cs = CO(iu) > 0; [r, c] = find(CO > 0);

f = figure('Position', [40 40 1660 960], 'Color', 'w'); tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
% a: stimulus design
ax = nexttile(tl); imagesc(ax, M); colormap(ax, [1 1 1; cM]); set(ax, 'YTick', 1:Np, 'XTick', 1:nc);
xlabel(ax, 'combination (stimulus), presented in this order'); ylabel(ax, 'assembly');
title(ax, sprintf('a: multigroup stimuli (%d pairs, %d triples)', sum(sum(M) == 2), sum(sum(M) == 3)));
% b, c: mean E->E weight between assemblies
ttl = {'b: mean E\rightarrowE weight between assemblies, multigroup (squares = co-stimulated)', ...
       'c: same pairs, single-assembly control (never co-stimulated)'};
Ws = {Wm, Wc};
for q = 1:2
    ax = nexttile(tl); imagesc(ax, Ws{q}); axis(ax, 'square'); clim(ax, S.weight_clim); colorbar(ax); hold(ax, 'on');
    plot(ax, c, r, 's', 'MarkerSize', 7, 'Color', 'k', 'LineWidth', 0.8);
    xlabel(ax, 'postsynaptic assembly'); ylabel(ax, 'presynaptic assembly'); title(ax, ttl{q});
end
% d: co-stimulated pairs vs the others, in both networks
ax = nexttile(tl); hold(ax, 'on');
grp = {Wm(iu(cs)), Wm(iu(~cs)), Wc(iu(cs)), Wc(iu(~cs))}; xs = [1 2 4 5]; cl = {cM, cM, cS, cS};
for k = 1:4
    v = grp{k}; jit = (rand(RandStream('mt19937ar', 'Seed', k), numel(v), 1) - 0.5) * 0.35;
    scatter(ax, xs(k) + jit, v, 18, cl{k}, 'filled', 'MarkerFaceAlpha', 0.35); plot(ax, xs(k) + [-0.3 0.3], mean(v) * [1 1], 'k', 'LineWidth', 2);
end
set(ax, 'XTick', xs, 'XTickLabel', {'co-stim.', 'not', 'co-stim.', 'not'}); ylabel(ax, 'mean E\rightarrowE weight between assemblies (pF)');
text(ax, 0.27, 0.92, 'multigroup', 'Units', 'normalized', 'HorizontalAlignment', 'center', 'Color', cM * 0.8, 'FontWeight', 'bold');
text(ax, 0.77, 0.92, 'single control', 'Units', 'normalized', 'HorizontalAlignment', 'center', 'Color', cS, 'FontWeight', 'bold');
title(ax, sprintf('d: co-stimulated pairs (n=%d) vs others (n=%d)', sum(cs), sum(~cs)));
% e: plastic I->E weight per E neuron, by number of assemblies it belongs to
ax = nexttile(tl); hold(ax, 'on');
nmem = zeros(1, Ne); for p = 1:Np, nmem(mem{p}) = nmem(mem{p}) + 1; end; nmem = min(nmem(1:last), 3);
nets = {Fc.W_trained, Fm.W_trained, Fx.W_trained}; col = [cS; cM; cX]; nq = 2 + has_matched; h = gobjects(1, nq);
for q = 1:nq
    X = nets{q}(Ne+1:end, 1:last); m = full(sum(X, 1) ./ max(sum(X > 0, 1), 1)); mu = zeros(1, 4);   % mean over existing synapses
    for k = 0:3
        v = sort(m(nmem == k)); mu(k+1) = mean(v); x = k + (q - 2) * 0.2;
        plot(ax, [x x], v(round([0.25 0.75] * numel(v))), '-', 'Color', col(q, :), 'LineWidth', 2);
    end
    h(q) = plot(ax, (0:3) + (q - 2) * 0.2, mu, 'o', 'Color', col(q, :), 'MarkerFaceColor', col(q, :), 'MarkerSize', 7);
end
y0 = yline(ax, P.jei0, 'k--', 'LineWidth', 1);
n = arrayfun(@(k) nnz(nmem == k), 0:3); names = {'0', '1', '2', '3+'};
set(ax, 'XTick', 0:3, 'XTickLabel', arrayfun(@(k) sprintf('%s (n=%d)', names{k}, n(k)), 1:4, 'UniformOutput', false)); xlim(ax, [-0.5 3.5]);
xlabel(ax, 'assemblies the E neuron belongs to'); ylabel(ax, 'mean incoming I\rightarrowE weight (pF)');
labels = {'single', 'multigroup', 'matched exposure'};
legend(ax, [h y0], [labels(1:nq), {'initial value'}], 'Location', 'northwest', 'Box', 'off');
title(ax, 'e: inhibitory input after training (dot = mean, bar = middle 50% of neurons)');
% f: within-assembly weight during multigroup training
ax = nexttile(tl); hold(ax, 'on'); expo = sum(M, 2); wi = Fm.acc.Wrec(:, 1:Np, 1); tt = 0:size(wi, 1) - 1; ne = max(expo) + 1; cmap = parula(ne);
for p = 1:Np, plot(ax, tt, wi(:, p), 'Color', [cmap(expo(p) + 1, :) 0.9], 'LineWidth', 1.2); end
xlabel(ax, 'Time (s)'); ylabel(ax, '\langleW_{in}\rangle per assembly (pF)'); title(ax, 'f: within-assembly weight, coloured by # combinations containing the assembly');
colormap(ax, cmap); clim(ax, [-0.5 ne - 0.5]); cb = colorbar(ax); cb.Label.String = '# combinations';
exportgraphics(f, fullfile(D.fig, 'fig_multigroup_weights.png'), 'Resolution', 150);
end

function Wab = pairmean(W, mem, Np)
% Mean weight of existing synapses from assembly a to assembly b, neurons shared by the two removed. Diagonal undefined.
Wab = nan(Np);
for a = 1:Np
    for b = 1:Np
        if a ~= b, Wab(a, b) = mean(nonzeros(W(setdiff(mem{a}, mem{b}), setdiff(mem{b}, mem{a})))); end
    end
end
end
