function train_all(nrep, matched_nrep, results_dir)
%TRAIN_ALL  Train the three networks of Section 4.3: single, multi and matched.
%   train_all                          the settings used in the report
%   train_all(1, 1, 'results_test')    short run to check that the code works (networks are barely trained)
%   Rerunning continues an interrupted run and skips finished ones.
if nargin < 1, nrep = 20; end            % repeats of the 20 stimuli (single and multi)
if nargin < 2, matched_nrep = 8; end     % repeats for the exposure-matched control
here = fileparts(mfilename('fullpath'));
if nargin < 3, results_dir = 'results'; end
addpath(fullfile(here, 'simulator'));
if exist(fullfile(here, 'simulator', ['lkd_core.' mexext]), 'file') == 0, build_mex(); end

seed = 1;                                 % network, assemblies and initial state (same for all three)
runs = {'single', 'single', nrep; 'multi', 'multi', nrep; 'matched', 'multimatched', matched_nrep};
for k = 1:size(runs, 1)
    [name, protocol, n] = runs{k, :};
    outdir = fullfile(here, results_dir, name);
    if exist(fullfile(outdir, 'final.mat'), 'file')
        fprintf('%s: already trained, skipping\n', name); continue
    end
    % stimulus 1000 ms, pause 3000 ms, 8 kHz extra input, no plasticity for the first 10 s,
    % 60 s of spontaneous activity after training
    lkd_train(name, protocol, seed, 'nrep', n, 'dur', 1000, 'gap', 3000, 'rate', 8, ...
        'nostdp', 10000, 'post_ms', 60000, 'combo_sizes', [2 3], 'outdir', outdir);
end
end
