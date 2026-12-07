classdef BalancedDesignTest < matlab.unittest.TestCase
    methods (Test)
        function design_properties(t)
            for seed = [1001 1002 1003 1004 5]
                c = lkd_balanced_combos(20, seed);
                sz = sum(c > 0, 2);
                t.verifyEqual(sum(sz == 2), 10); t.verifyEqual(sum(sz == 3), 10);
                cnt = histcounts(c(c > 0), 0.5:1:20.5);
                t.verifyTrue(all(cnt == 2 | cnt == 3)); t.verifyEqual(sum(cnt == 3), 10);
                keys = arrayfun(@(i) mat2str(c(i, c(i, :) > 0)), 1:20, 'UniformOutput', false);
                t.verifyEqual(numel(unique(keys)), 20);
                for i = 1:20, g = c(i, c(i, :) > 0); t.verifyEqual(numel(unique(g)), numel(g)); end
            end
        end
        function deterministic_and_seed_dependent(t)
            t.verifyEqual(lkd_balanced_combos(20, 7), lkd_balanced_combos(20, 7));
            t.verifyNotEqual(lkd_balanced_combos(20, 7), lkd_balanced_combos(20, 8));
        end
        function union_patterns(t)
            pop = -ones(20, 50); for p = 1:20, m = (p-1)*5 + (1:5); pop(p, 1:5) = m; end
            pop(2, 1:6) = [6 7 8 9 10 3];                     % assembly 2 overlaps assembly 1 on neuron 3
            c = [1 2 0; 3 4 5]; PAT = lkd_patterns_from_combos(pop, c);
            t.verifyEqual(PAT(21, PAT(21, :) > 0), unique([1:5, 6:10, 3]));   % union: neuron 3 once
            t.verifyEqual(PAT(22, PAT(22, :) > 0), 11:25);
            t.verifyEqual(PAT(1:20, 1:50), pop);
        end
        function matches_lkd_multi_patterns(t)
            pop = -ones(20, 300); rs = RandStream('mt19937ar', 'Seed', 3);
            for p = 1:20, m = find(rs.rand(4000, 1) < .05)'; pop(p, 1:numel(m)) = m; end
            [P1, c1] = lkd_multi_patterns(pop, 20, 1001);
            P2 = lkd_patterns_from_combos(pop, c1);
            t.verifyEqual(P2, P1);
        end
    end
end
