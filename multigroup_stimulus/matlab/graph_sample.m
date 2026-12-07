function out = graph_sample(pop)
%GRAPH_SAMPLE  Up to 17 random neurons from each of assemblies 1-3, as [neuron, assembly] rows (fixed seed).
rs = RandStream('mt19937ar', 'Seed', 3); sel = []; grp = [];
for p = 1:3
    m = setdiff(pop(p, pop(p, :) > 0), sel); k = m(randperm(rs, numel(m), min(17, numel(m))));
    sel = [sel k]; grp = [grp p * ones(1, numel(k))]; %#ok<AGROW>
end
out = [sel(:) grp(:)];
end
