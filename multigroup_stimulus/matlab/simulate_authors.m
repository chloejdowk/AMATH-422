function simulate_authors(S)
%SIMULATE_AUTHORS  Optional. Spontaneous activity of the authors' trained network and of its untrained counterpart.
%   trained.h5 holds only final weights and assembly membership. The untrained network is rebuilt on the same
%   connections (training never adds or removes any): E->E = jee0, I->E = jei0, fixed E->I and I->I kept as stored.
%   Uses the paper's default parameters, whatever your experiment changes. Writes results/authors/.
if nargin < 1, S = mg_settings(); end
D = mg_paths(S);
if exist(fullfile(D.root, 'simulator', ['lkd_core.' mexext]), 'file') == 0, build_mex(); end
[W1, pop] = lkd_load_trained(S.trained_h5);
P = lkd_params(); Ne = P.Ne; E = 1:Ne; I = Ne+1:Ne+P.Ni;
W0 = W1;
W0(E, E) = P.jee0 * spones(W1(E, E));
W0(I, E) = P.jei0 * spones(W1(I, E));
assert(nnz(W0) == nnz(W1) && isequal(W0(:, I), W1(:, I)));
raster0 = run_spont(W0, pop, 9000, 10000, [1000 9000], S.nthreads);     % plasticity off
raster1 = run_spont(W1, pop, 40000, 5000, [10000 40000], S.nthreads);   % plasticity on from 5 s
seed = 77; %#ok<NASGU>
save(fullfile(D.authors, 'spontaneous.mat'), 'raster0', 'raster1', 'seed', '-v7');
writematrix(graph_sample(pop), fullfile(D.authors, 'graph_sample.csv'));
end

function raster = run_spont(W, pop, T, t_plastic, window, nthreads)
P = lkd_params('t_estdp_on', t_plastic, 't_istdp_on', t_plastic, 'nthreads', nthreads);
S = lkd_init_state(W, P, 77);
REC = lkd_rec(P, pop, [], 'bin_ms', 1000, 'windows', window);
[~, R] = lkd_run(S, P, T, zeros(0, 3), pop, REC);
raster = R.raster;
end
