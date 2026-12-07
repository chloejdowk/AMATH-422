function S = lkd_init_state(W, P, seed)
%LKD_INIT_STATE  Neuron/synapse state as set up at the start of sim() in sim.jl.
%   Note the sim.jl quirks kept here: u and v filters start at 0 (vre*zeros), and
%   sumwee0/Nee (the target row sums for normalization) are computed from the weights given.
if nargin < 3 || isempty(seed), seed = 1; end
Ne = P.Ne; N = P.Ne + P.Ni;
rs = RandStream('mt19937ar', 'Seed', seed);
S.W = W;
rx = [P.rex * ones(Ne, 1); P.rix * ones(N - Ne, 1)];
S.v = P.vre + (P.vth0 - P.vre) * rs.rand(N, 1);
S.nextx = -log(rs.rand(N, 1)) ./ rx;
S.rx = rx;
S.vth = P.vth0 * ones(N, 1);
S.wadapt = P.aw_adapt * (P.vre - P.vleake) * ones(N, 1);
S.lastSpike = -100 * ones(N, 1);
S.trace = zeros(N, 1); S.u = zeros(N, 1); S.vb = zeros(N, 1); S.x = zeros(N, 1);
S.xer = zeros(N, 1); S.xed = zeros(N, 1); S.xir = zeros(N, 1); S.xid = zeros(N, 1);
S.fE = zeros(N, 1); S.fI = zeros(N, 1);
S.ns = zeros(N, 1);
WE = W(1:Ne, 1:Ne);
S.sumwee0 = full(sum(WE, 1))';
S.Nee = full(sum(WE > 0, 1))';
S.tt = 0;
S.rng = zeros(4, N, 'uint64');   % per-cell xoshiro256++ streams; all-zero => lkd_core seeds them from rng_seed
S.rng_seed = double(seed);
S.expstream = []; S.expstream_i = zeros(N, 1);   % test hook: L x N matrix of Exp(1) draws, one column per cell
end
