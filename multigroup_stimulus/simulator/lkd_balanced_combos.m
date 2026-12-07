function combos = lkd_balanced_combos(Npop, seed)
%LKD_BALANCED_COMBOS  20 fixed, distinct combinations of 2 or 3 assemblies with balanced exposure.
%   10 pairs and 10 triples (mean size 2.5). Every assembly appears in 2 or 3 combinations (Npop/2 of them in 3),
%   so per-assembly exposure differs by at most 1 combination per cycle (the random draw of lkd_multi_patterns
%   can leave an assembly unstimulated). Requires Npop = 20. Rejection sampling; deterministic given seed.
%   Returns ncombos x 3, 0 = unused slot.
assert(Npop == 20, 'balanced design implemented for 20 assemblies');
rs = RandStream('mt19937ar', 'Seed', seed); ncomb = 20;
sizes = [2*ones(1,10), 3*ones(1,10)];
for attempt = 1:200000
    three = randperm(rs, Npop, Npop/2);                      % assemblies that appear 3 times
    cnt = 2*ones(1, Npop); cnt(three) = 3;
    slots = repelem(1:Npop, cnt); slots = slots(randperm(rs, numel(slots)));
    sz = sizes(randperm(rs, ncomb)); pos = [0 cumsum(sz)];
    ok = true; combos = zeros(ncomb, 3); keys = strings(ncomb, 1);
    for i = 1:ncomb
        g = slots(pos(i)+1:pos(i+1));
        if numel(unique(g)) < numel(g), ok = false; break; end
        g = sort(g); combos(i, 1:numel(g)) = g; keys(i) = strjoin(string(g), '-');
    end
    if ok && numel(unique(keys)) == ncomb, return; end
end
error('lkd_balanced_combos: no valid design found');
end
