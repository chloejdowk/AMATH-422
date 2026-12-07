function [PATm, combos] = lkd_multi_patterns(pop, ncombos, seed, sizes)
%LKD_MULTI_PATTERNS  Stimulus patterns that drive several assemblies at once.
%   Builds ncombos FIXED combinations; each combination is a random set of k assemblies with k drawn
%   uniformly from sizes (default [2 3]), without repeating a combination. The pattern for a combination is
%   the UNION of its assemblies' members, so every targeted neuron receives the same single +rate drive as
%   in the original single-assembly protocol (a neuron in two assemblies of the combination is not driven twice).
%   Returns PATm = [pop; union patterns] (rows 1..Npop are the original assemblies, rows Npop+1.. the combos),
%   padded with -1, and combos (ncombos x max(sizes), 0 = unused slot).
if nargin < 4 || isempty(sizes), sizes = [2 3]; end
Npop = size(pop, 1); rs = RandStream('mt19937ar', 'Seed', seed);
combos = zeros(ncombos, max(sizes)); seen = containers.Map('KeyType','char','ValueType','logical');
for i = 1:ncombos
    while true
        k = sizes(1 + floor(rs.rand * numel(sizes)));
        g = sort(randperm(rs, Npop, k));
        key = mat2str(g);
        if ~isKey(seen, key), seen(key) = true; break; end
    end
    combos(i, 1:k) = g;
end
U = cell(ncombos, 1);
for i = 1:ncombos
    g = combos(i, combos(i, :) > 0);
    m = [];
    for a = g, m = [m, pop(a, pop(a, :) > 0)]; end %#ok<AGROW>
    U{i} = unique(m);
end
nmax = max(size(pop, 2), max(cellfun(@numel, U)));
PATm = -ones(Npop + ncombos, nmax);
PATm(1:Npop, 1:size(pop, 2)) = pop;
for i = 1:ncombos, PATm(Npop + i, 1:numel(U{i})) = U{i}; end
end
