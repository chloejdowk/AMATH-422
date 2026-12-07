function S = mg_settings(varargin)
%MG_SETTINGS  Everything you would normally change. Edit the values here, or override them:
%   S = mg_settings('experiment', 'strong_stim', 'rate', 12);
%   S = mg_settings('experiment', 'fast_ltp', 'params', {'altp', 0.002});
%   train_all(S); plot_all(S);
%   Give every new set of parameters its own experiment name; results go to results/<experiment>/.

S.experiment = 'default';
S.seed = 1;                 % network, assemblies, initial state (the same for all protocols)

% model parameters: any field of simulator/lkd_params.m, as name/value pairs
S.params = {};              % e.g. {'altp', 0.0014, 'jeemax', 21.4, 'p', 0.2}

% stimulation protocol (times in ms)
S.nrep = 20;                % repeats of the stimulus set (single and multigroup)
S.dur = 1000;               % stimulus duration
S.gap = 3000;               % pause between stimuli
S.rate = 8;                 % extra external input rate during a stimulus (kHz)
S.nostdp = 10000;           % initial period without plasticity (at least 9000: used for the "before" panels)
S.post_ms = 60000;          % spontaneous activity after training (at least 40000: used for the "after" panels)

% multigroup stimuli
S.combo_sizes = [2 3];      % each stimulus drives this many assemblies (drawn at random)
S.combos = [];              % or list them yourself: one row per stimulus, assembly numbers, 0 = unused
S.run_matched = true;       % extra run with balanced combinations and matched exposure (needs 20 assemblies)
S.matched_nrep = 8;         % 8 gives each assembly about as many presentations as nrep = 20 in 'single'

S.nthreads = 0;             % 0 = all cores
S.trained_h5 = getenv('LKD_TRAINED_H5');   % optional: the authors' trained network (see README)
if isempty(S.trained_h5), S.trained_h5 = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'trained.h5'); end
S.weight_clim = [2 6];      % colour range (pF) of the assembly-to-assembly weight panels

for k = 1:2:numel(varargin)
    assert(isfield(S, varargin{k}), 'unknown setting "%s"', varargin{k});
    S.(varargin{k}) = varargin{k+1};
end
assert(S.nostdp >= 9000 && S.post_ms >= 40000, 'the figures need nostdp >= 9000 and post_ms >= 40000');
assert(~strcmp(S.experiment, 'authors'), '"authors" is reserved');
end
