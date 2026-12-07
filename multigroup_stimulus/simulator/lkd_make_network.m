function [W, popmembers] = lkd_make_network(P, seed)
%LKD_MAKE_NETWORK  Port of simnew(): initial unpotentiated weights and assembly membership.
%   W(i,j) = weight from presynaptic i to postsynaptic j (sparse, N x N), as in sim.jl.
%   popmembers is Npop x Nmaxmembers, 1-based neuron indices padded with -1
%   (the padding used by trained.h5; simnew in sim.jl pads with 0, which would crash the stim loop).
if nargin > 1 && ~isempty(seed), rs = RandStream('mt19937ar', 'Seed', seed); else, rs = RandStream('mt19937ar', 'Seed', 'shuffle'); end
Ne = P.Ne; Ni = P.Ni; N = Ne + Ni;
I = cell(N, 1); V = cell(N, 1);
for j = 1:N                                       % column j = postsynaptic neuron
    pre = find(rs.rand(N, 1) < P.p);
    pre(pre == j) = [];
    if j <= Ne
        val = [P.jee0 * ones(nnz(pre <= Ne), 1); P.jei0 * ones(nnz(pre > Ne), 1)];
    else
        val = [P.jie * ones(nnz(pre <= Ne), 1); P.jii * ones(nnz(pre > Ne), 1)];
    end
    I{j} = pre; V{j} = val;                       % pre sorted ascending, E first, so val order matches
end
cnt = cellfun(@numel, I);
jj = repelem((1:N)', cnt);
W = sparse(vertcat(I{:}), jj, vertcat(V{:}), N, N);
popmembers = -ones(P.Npop, P.Nmaxmembers);
for pp = 1:P.Npop
    members = find(rs.rand(Ne, 1) < P.pmembership);
    if numel(members) > size(popmembers, 2), popmembers(:, end+1:numel(members)) = -1; end   % keep -1 padding
    popmembers(pp, 1:numel(members)) = members';
end
end
