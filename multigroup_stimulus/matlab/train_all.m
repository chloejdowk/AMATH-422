function train_all(S)
%TRAIN_ALL  Train from scratch: single-assembly, multigroup and (optionally) matched-exposure networks.
%   train_all                      default settings (roughly 15-30 min per 1600 s run on an 8-core Apple laptop)
%   train_all(mg_settings(...))    your settings
%   Rerunning continues an interrupted run and skips finished ones. A run made with different settings is never
%   reused: choose a new experiment name instead.
if nargin < 1, S = mg_settings(); end
D = mg_paths(S);
if exist(fullfile(D.root, 'simulator', ['lkd_core.' mexext]), 'file') == 0, build_mex(); end
runs = {'single', 'single', S.nrep; 'multi', 'multi', S.nrep};
if S.run_matched, runs(end+1, :) = {'matched', 'multimatched', S.matched_nrep}; end
for k = 1:size(runs, 1)
    [name, protocol, nrep] = runs{k, :};
    outdir = fullfile(D.results, name);
    opts = {'nrep', nrep, 'dur', S.dur, 'gap', S.gap, 'rate', S.rate, 'nostdp', S.nostdp, 'post_ms', S.post_ms, ...
            'combo_sizes', S.combo_sizes, 'combos', S.combos, 'params', S.params, 'nthreads', S.nthreads, 'outdir', outdir};
    if exist(fullfile(outdir, 'init.mat'), 'file'), check_same_settings(outdir, S, protocol, nrep); end
    if exist(fullfile(outdir, 'final.mat'), 'file')
        fprintf('%s: already trained, skipping\n', name); continue
    end
    delete(fullfile(D.derived, '*'));                        % results computed from older runs are now out of date
    lkd_train(name, protocol, S.seed, opts{:});
end
export_for_python(S);
end

function check_same_settings(outdir, S, protocol, nrep)
old = load(fullfile(outdir, 'init.mat'), 'P', 'o', 'protocol', 'seed', 'combos');
P = lkd_params('t_estdp_on', S.nostdp, 't_istdp_on', S.nostdp, S.params{:});
ignore = {'nthreads', 'verbose'};
same = isequal(rmfield(old.P, ignore), rmfield(P, ignore)) && strcmp(old.protocol, protocol) && old.seed == S.seed ...
    && old.o.nrep == nrep && old.o.dur == S.dur && old.o.gap == S.gap && old.o.rate == S.rate ...
    && old.o.nostdp == S.nostdp && old.o.post_ms == S.post_ms;
if strcmp(protocol, 'multi')
    if ~isempty(S.combos)
        same = same && isequal(old.combos, S.combos);
    else
        sizes = unique(sum(old.combos > 0, 2));
        same = same && all(ismember(sizes, S.combo_sizes)) && (~isfield(old.o, 'combo_sizes') || isequal(old.o.combo_sizes, S.combo_sizes)) ...
            && (~isfield(old.o, 'combos') || isempty(old.o.combos));
    end
end
assert(same, ['%s holds a run made with different settings. Use a new experiment name, e.g. ' ...
    'mg_settings(''experiment'', ''my_change'', ...), or delete that folder.'], outdir);
end
