function plot_fig_assembly_formation(S, runname)
%PLOT_FIG_ASSEMBLY_FORMATION  Panels b-e in the style of Fig. 2 of Litwin-Kumar & Doiron (2014), excitatory only.
%   plot_fig_assembly_formation(S, 'multi')     your multigroup run (or 'single', 'matched')
%   plot_fig_assembly_formation(S, 'authors')   the authors' trained network (run simulate_authors first)
if nargin < 1 || isempty(S), S = mg_settings(); end
if nargin < 2, runname = 'multi'; end
D = mg_paths(S);
authors = strcmp(runname, 'authors');
if authors
    [F, I0] = load_authors(D, S);
else
    F = load(fullfile(D.results, runname, 'final.mat'), 'W_trained', 'pop', 'acc', 'post', 'P');
    I0 = load(fullfile(D.results, runname, 'init.mat'), 'W0');
end
pop = F.pop; Ne = F.P.Ne; Np = F.P.Npop; jeemax = F.P.jeemax;
fig = figure('Position', [50 50 1300 900], 'Color', 'w');
tl = tiledlayout(fig, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
% b: Win and Wout
lab = {'\langle W_{in}\rangle (pF)', '\langle W_{out}\rangle (pF)'}; tile = [1 4];
if authors, [Win, Wout] = win_wout(F.W_trained, pop, Ne); final = {Win, Wout}; end
for k = 1:2
    ax = nexttile(tl, tile(k)); hold(ax, 'on'); ylabel(ax, lab{k});
    if authors                                          % no training history exists: final value per assembly
        plot(ax, 1:Np, final{k}, 'ko', 'MarkerFaceColor', [0.7 0.7 0.7]); xlim(ax, [0 Np + 1]); xlabel(ax, 'Assembly');
        if k == 1, title(ax, 'b: final weights (training history not in file)'); ylim(ax, [2 jeemax + 0.6]); yline(ax, jeemax, ':'); end
    else
        tt = (0:size(F.acc.Wrec, 1) - 1)';                               % one record per second
        plot(ax, tt, F.acc.Wrec(:, 1:Np, k), 'Color', [0.7 0.7 0.7]); plot(ax, tt, mean(F.acc.Wrec(:, 1:Np, k), 2), 'k', 'LineWidth', 1.5);
        xlabel(ax, 'Time (s)');
        if k == 1, yline(ax, jeemax, ':'); title(ax, 'b: within-assembly weight'); end
    end
end
% c: strong E->E connections (> half of maximum) among sampled neurons of assemblies 1-3
smp = graph_sample(pop); sel = smp(:, 1)'; grp = smp(:, 2)';
ang = 2 * pi * (0:numel(sel)-1) / numel(sel); xy = [cos(ang)' sin(ang)'];
Wsel = {full(I0.W0(sel, sel)), full(F.W_trained(sel, sel))}; tile = [2 5]; ttl = {'c: before training', 'c: after training'};
for s = 1:2
    ax = nexttile(tl, tile(s)); hold(ax, 'on'); [i, j] = find(Wsel{s} > 0.5 * jeemax);
    for k = 1:numel(i), plot(ax, xy([i(k) j(k)], 1), xy([i(k) j(k)], 2), '-', 'Color', [1 0.55 0 0.5]); end
    scatter(ax, xy(:, 1), xy(:, 2), 30, grp, 'filled'); axis(ax, 'equal', 'off'); title(ax, ttl{s}); colormap(ax, lines(3));
end
% d: 3 s rasters, rows grouped by assembly (a neuron in several assemblies appears in each)
tile = [3 6]; ttl = {'d: spontaneous, before', 'd: spontaneous, after'};
R = {F.acc.raster, F.post.R.raster}; t0 = [2000, F.post.t0 + 12000];
for s = 1:2
    ax = nexttile(tl, tile(s)); hold(ax, 'on');
    Rk = R{s}(:, R{s}(2, :) > t0(s) & R{s}(2, :) <= t0(s) + 3000); row = 0; X = []; Y = [];
    for p = 1:Np
        m = pop(p, pop(p, :) > 0); [tf, loc] = ismember(Rk(1, :), m);
        X = [X Rk(2, tf) - t0(s)]; Y = [Y row + loc(tf)]; row = row + numel(m); %#ok<AGROW>
    end
    plot(ax, X / 1000, Y, 'k.', 'MarkerSize', 2); xlim(ax, [0 3]); ylim(ax, [0 row]);
    xlabel(ax, 'Time (s)'); ylabel(ax, 'Neuron (grouped by assembly)'); title(ax, ttl{s});
end
% e: assembly firing rate in 100 ms bins
tile = [8 9]; ttl = {'e: assembly rate (Hz), before', 'e: assembly rate (Hz), after'};
span = {[1000 9000], F.post.t0 + [10000 40000]};
for s = 1:2
    Rt = assembly_rates(R{s}, pop, span{s}, 100);
    ax = nexttile(tl, tile(s)); imagesc(ax, (1:size(Rt, 1)) * 0.1 - 0.05, 1:Np, Rt'); clim(ax, [0 15]); colorbar(ax);
    xlabel(ax, 'Time (s)'); ylabel(ax, 'Assembly'); title(ax, ttl{s}); xlim(ax, [0 min(10, size(Rt, 1) * 0.1)]);
end
if authors, title(tl, 'Litwin-Kumar and Doiron trained network (trained.h5); spontaneous activity simulated here'); end
exportgraphics(fig, fullfile(D.fig, ['fig_assembly_formation_' runname '.png']), 'Resolution', 150);
end

function Rt = assembly_rates(raster, pop, tspan, binms)
% raster: 2 x nspikes [neuron; time_ms]. Returns nbins x Npop mean member rate in Hz.
r = raster(:, raster(2, :) > tspan(1) & raster(2, :) <= tspan(2));
edges = tspan(1):binms:tspan(2); Rt = zeros(numel(edges) - 1, size(pop, 1));
for p = 1:size(pop, 1)
    m = pop(p, pop(p, :) > 0);
    Rt(:, p) = histcounts(r(2, ismember(r(1, :), m)), edges)' / (numel(m) * binms / 1000);
end
end

function [F, I0] = load_authors(D, S)
[W1, pop] = lkd_load_trained(S.trained_h5);
L = load(fullfile(D.authors, 'spontaneous.mat')); P = lkd_params(); E = 1:P.Ne; I = P.Ne+1:size(W1, 1);
W0 = W1; W0(E, E) = P.jee0 * spones(W1(E, E)); W0(I, E) = P.jei0 * spones(W1(I, E));      % as in simulate_authors
F = struct('W_trained', W1, 'pop', pop, 'P', P, 'acc', struct('raster', L.raster0), 'post', struct('t0', 0, 'R', struct('raster', L.raster1)));
I0 = struct('W0', W0);
end

function [Win, Wout] = win_wout(W, pop, Ne)
% Mean existing E->E weight within each assembly, and from its members to E non-members.
Win = zeros(size(pop, 1), 1); Wout = Win;
for p = 1:size(pop, 1)
    m = pop(p, pop(p, :) > 0);
    Win(p) = mean(nonzeros(W(m, m))); Wout(p) = mean(nonzeros(W(m, setdiff(1:Ne, m))));
end
end
