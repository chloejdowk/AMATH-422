function PATm = lkd_patterns_from_combos(pop, combos)
%LKD_PATTERNS_FROM_COMBOS  [pop; union patterns] for given combinations (same construction as lkd_multi_patterns).
%   Each pattern is the UNION of the member neurons of its assemblies (a neuron in two of them is driven once).
Npop = size(pop, 1); nc = size(combos, 1); U = cell(nc, 1);
for i = 1:nc
    g = combos(i, combos(i, :) > 0); m = [];
    for a = g, m = [m, pop(a, pop(a, :) > 0)]; end %#ok<AGROW>
    U{i} = unique(m);
end
nmax = max(size(pop, 2), max(cellfun(@numel, U)));
PATm = -ones(Npop + nc, nmax); PATm(1:Npop, 1:size(pop, 2)) = pop;
for i = 1:nc, PATm(Npop + i, 1:numel(U{i})) = U{i}; end
end
