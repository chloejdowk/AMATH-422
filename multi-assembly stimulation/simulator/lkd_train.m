function out = lkd_train(name, protocol, seed, varargin)
%LKD_TRAIN  Train the LK&D 2014 network with the paper's stimulation protocol (resumable, checkpointed).
%
%   out = lkd_train(name, protocol, seed, 'Name', value, ...)
%
%   protocol  'single'  paper protocol: stimulus i = 1..20 (one assembly each) presented in order, nrep times
%             'multi'   same timing, but each presentation drives a FIXED random combination of 2-3 assemblies
%                       at once (see lkd_multi_patterns); 20 combinations presented in order, nrep times
%   Options   'nrep' (20), 'dur' (1000 ms), 'gap' (3000 ms), 'rate' (8 kHz), 'nostdp' (10000 ms),
%             'seg_ms' (100000), 'outdir' (results/<name>), 'params' (cell of lkd_params overrides),
%             'post_ms' (60000: spontaneous period after training, with raster), 'nthreads',
%             'combo_sizes' ([2 3]) or 'combos' (ncombos x k assembly numbers, 0 = unused) for 'multi'.
%   Saves   outdir/init.mat (W0, pop, combos), ckpt.mat (resume), final.mat (W, S, pop, records).
o = struct('combo_sizes',[2 3],'combos',[],'nrep',20,'dur',1000,'gap',3000,'rate',8,'nostdp',10000,'seg_ms',100000,'outdir',[],'params',{{}},'post_ms',60000,'nthreads',0);
for k = 1:2:numel(varargin), o.(varargin{k}) = varargin{k+1}; end
root = fileparts(mfilename('fullpath'));
if isempty(o.outdir), o.outdir = fullfile(root, 'results', name); end
if ~exist(o.outdir, 'dir'), mkdir(o.outdir); end
logf = fullfile(o.outdir, 'train.log'); lg = @(varargin) local_log(logf, varargin{:});
P = lkd_params('t_estdp_on', o.nostdp, 't_istdp_on', o.nostdp, 'nthreads', o.nthreads, o.params{:});
N = P.Ne + P.Ni;
ck = fullfile(o.outdir, 'ckpt.mat'); ini = fullfile(o.outdir, 'init.mat');
if exist(ck, 'file')
    L = load(ck); S = L.S; acc = L.acc; PATm = L.PATm; pop = L.pop; seq = L.seq; combos = L.combos; lg('resumed from checkpoint at t=%.0f s', S.tt * P.dt / 1000);
else
    [W0, pop] = lkd_make_network(P, seed);
    if strcmp(protocol, 'single')
        PATm = pop; combos = []; seq = repmat(1:P.Npop, 1, o.nrep);
    elseif strcmp(protocol, 'multimatched')   % exposure-matched control: balanced combinations, use nrep = 8
        combos = lkd_balanced_combos(P.Npop, seed + 1000);
        PATm = lkd_patterns_from_combos(pop, combos);
        seq = repmat(P.Npop + (1:P.Npop), 1, o.nrep);
    elseif strcmp(protocol, 'multi')
        if isempty(o.combos)
            [PATm, combos] = lkd_multi_patterns(pop, P.Npop, seed + 1000, o.combo_sizes);
        else
            combos = o.combos; PATm = lkd_patterns_from_combos(pop, combos);
        end
        seq = repmat(P.Npop + (1:size(combos, 1)), 1, o.nrep);
    else, error('protocol must be single or multi'); end
    save(ini, 'W0', 'pop', 'combos', 'P', 'protocol', 'seed', 'o', '-v7.3');
    S = lkd_init_state(W0, P, seed);
    acc = struct('E', [], 'I', [], 'A', zeros(0, P.Npop), 'Wrec', zeros(0, 32, 2), 'raster', zeros(2, 0));
    lg('initialised: protocol=%s seed=%d nnz=%d', protocol, seed, nnz(W0));
end
EVall = lkd_events(seq, o.nostdp, o.dur, o.gap, o.rate);
Ttrain = o.nostdp + numel(seq) * (o.dur + o.gap);
REC0 = lkd_rec(P, pop, [], 'bin_ms', 1000, 'wrec_ms', 1000);
t_wall0 = tic; t_last_ck = tic;
while S.tt * P.dt < Ttrain - 1e-6
    t0 = S.tt * P.dt; seg = min(o.seg_ms, Ttrain - t0);
    REC = REC0; REC.windows = zeros(0, 2);
    if t0 == 0, REC.windows = [1000 9000]; end               % spontaneous raster before training
    ev = EVall(EVall(:, 1) > t0 & EVall(:, 1) <= t0 + seg + 1e-9, :);
    ts = tic; [S, R] = lkd_run(S, P, seg, ev, PATm, REC);
    acc = local_accumulate(acc, R, t0 == 0, round(seg / 1000), P);
    wa = squeeze(R.Wrec(end, 1:P.Npop, 1, 1)); wo = squeeze(R.Wrec(end, 1:P.Npop, 2, 1));
    lg('t=%7.0f s  wall %5.1fs  rateE %.2f Hz rateI %.2f Hz  Win(mean) %.2f Wout(mean) %.2f', (t0 + seg) / 1000, toc(ts), ...
        mean(R.Ecount(1:end-1)) / P.Ne, mean(R.Icount(1:end-1)) / P.Ni, mean(wa), mean(wo));
    if toc(t_last_ck) > 120 || S.tt * P.dt >= Ttrain - 1e-6
        save(ck, 'S', 'acc', 'PATm', 'pop', 'seq', 'combos', '-v7'); t_last_ck = tic; lg('checkpoint saved');
    end
end
lg('training done, total wall %.1f min', toc(t_wall0) / 60);
W_trained = S.W;
% spontaneous activity after training (plasticity on), with raster
t0 = S.tt * P.dt; REC = REC0; REC.windows = [t0 + 10000, t0 + 40000];
[S, Rp] = lkd_run(S, P, o.post_ms, zeros(0, 3), PATm, REC);
post = struct('R', Rp, 't0', t0);
lg('post-training spontaneous done');
final = fullfile(o.outdir, 'final.mat');
save(final, 'W_trained', 'S', 'pop', 'combos', 'acc', 'post', 'P', 'protocol', 'seed', 'o', '-v7.3');
lg('saved %s (total wall %.1f min)', final, toc(t_wall0) / 60);
out = final;
end

function acc = local_accumulate(acc, R, first, nsec, P)
nb = numel(R.Ecount);                          % nsec + 1 (last bin holds only the final step)
E = R.Ecount; I = R.Icount; A = R.Acount;
if ~isempty(acc.E)                              % carry the straggler bin of the previous segment into this segment's first bin
    E(1) = E(1) + acc.E(end); I(1) = I(1) + acc.I(end); A(1, :) = A(1, :) + acc.A(end, :);
    acc.E(end) = []; acc.I(end) = []; acc.A(end, :) = [];
end
acc.E = [acc.E; E]; acc.I = [acc.I; I]; acc.A = [acc.A; A];
W = permute(R.Wrec(:, 1:32, :, 1), [1 2 3]);    % nrec x 32 x 2 (set A)
if ~first, W = W(2:end, :, :); end
acc.Wrec = cat(1, acc.Wrec, W);
acc.raster = [acc.raster, R.raster];
end
function local_log(f, fmt, varargin)
s = sprintf(['[%s] ' fmt '\n'], datestr(now, 'HH:MM:SS'), varargin{:}); fprintf('%s', s);
fid = fopen(f, 'a'); fprintf(fid, '%s', s); fclose(fid);
end
