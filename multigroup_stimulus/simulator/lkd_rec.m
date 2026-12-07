function REC = lkd_rec(P, popA, popB, varargin)
%LKD_REC  Recording options for lkd_core.
%   REC = lkd_rec(P, popA, popB, 'bin_ms',1000,'wrec_ms',0,'windows',zeros(0,2))
%   popA/popB: assembly membership matrices (Npop x Nmax, padded -1) or [] .
%   Wrec(:,p,1,set) = mean within-assembly weight; Wrec(:,p,2,set) = mean weight from p onto non-members.
N = P.Ne + P.Ni;
REC.bin_ms = 1000; REC.wrec_ms = 0; REC.windows = zeros(0, 2);
for k = 1:2:numel(varargin), REC.(varargin{k}) = varargin{k+1}; end
[REC.maskA, REC.npopA] = local_mask(popA, N);
[REC.maskB, REC.npopB] = local_mask(popB, N);
end
function [m, np] = local_mask(pop, N)
m = zeros(N, 1); np = 0;
if isempty(pop), return; end
np = size(pop, 1);
assert(np <= 20, 'at most 20 assemblies per set (bitmask limit 2^31 as double->uint32 is safe to 31)');
for p = 1:np
    idx = pop(p, pop(p, :) > 0);
    m(idx) = m(idx) + 2^(p - 1);
end
end
