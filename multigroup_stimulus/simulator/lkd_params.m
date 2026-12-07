function P = lkd_params(varargin)
%LKD_PARAMS  Default parameters of Litwin-Kumar & Doiron (2014), exactly as in sim.jl.
%   P = lkd_params()                       defaults (sim.jl values)
%   P = lkd_params('name',value,...)       override any field
%
% Values that differ between sim.jl and the paper's Table 2 are noted inline.
P.Ne = 4000; P.Ni = 1000; P.p = 0.2;
P.jee0 = 2.86;      % sim.jl value. Paper Table 2 lists 2.76 pF.  trained.h5 has mean nonzero EE = 2.860.
P.jei0 = 48.7; P.jie = 1.27; P.jii = 16.2;
% membrane
P.taue = 20; P.taui = 20; P.vleake = -70; P.vleaki = -62; P.deltathe = 2; P.C = 300;
P.erev = 0; P.irev = -75; P.vth0 = -52; P.ath = 10; P.tauth = 30; P.vre = -60; P.taurefrac = 1;
P.aw_adapt = 4; P.bw_adapt = .805; P.tauw_adapt = 150;
% synapses
P.tauerise = 1; P.tauedecay = 6; P.tauirise = .5; P.tauidecay = 2;
P.rex = 4.5; P.rix = 2.25;                   % external rates (kHz)
P.jeemin = 1.78; P.jeemax = 21.4; P.jeimin = 48.7; P.jeimax = 243;
P.jex = 1.78; P.jix = 1.27;
% voltage STDP (EE) and inhibitory STDP
P.altd = .0008; P.altp = .0014; P.thetaltd = -70; P.thetaltp = -49;
P.tauu = 10; P.tauv = 7; P.taux = 15;
P.tauy = 20; P.eta = 1; P.r0 = .003;
% simulation
P.dt = .1; P.vpeak = 20; P.dtnormalize = 20;
P.T = 2000;                                  % duration of one call (ms)
P.t_estdp_on = 1000; P.t_istdp_on = 1000;    % sim.jl: stdpdelay = 1000 ms (paper training uses 10 s)
% switches (defaults reproduce sim.jl)
P.norm_on = 1; P.estdp_on = 1; P.istdp_on = 1; P.recurE = 1;
P.verbose = 0; P.nthreads = 0;   % nthreads 0 = use all cores
P.quirk_julia = 1;   % 1: keep sim.jl's "cc < Ne" treatment of neuron Ne (see README_quirks)
% population structure
P.Npop = 20; P.pmembership = .05; P.Nmaxmembers = 300;
for k = 1:2:numel(varargin)
    if ~isfield(P, varargin{k}) && ~strcmp(varargin{k}, 'r0vec')
        error('lkd_params:unknown', 'unknown parameter %s', varargin{k});
    end
    P.(varargin{k}) = varargin{k+1};
end
if ~isfield(P, 'r0vec'), P.r0vec = P.r0 * ones(P.Ne + P.Ni, 1); end
end
