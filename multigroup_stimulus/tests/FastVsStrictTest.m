classdef FastVsStrictTest < matlab.unittest.TestCase
    % Production build (precomputed reciprocals) vs literal-arithmetic build.
    % Same algebra, different rounding => trajectories diverge chaotically after a while, so we require
    % (i) identical spikes early on and (ii) matching population statistics later.
    methods (Test)
        function early_identical_then_statistically_equal(tc)
            P = lkd_params('Ne',80,'Ni',20,'t_estdp_on',30,'t_istdp_on',30,'jee0',8,'rex',6,'rix',3);
            [W, pop] = lkd_make_network(P, 11); S = lkd_init_state(W, P, 5);
            rs = RandStream('mt19937ar','Seed',3); S.expstream = -log(rs.rand(8000, P.Ne+P.Ni)); S.expstream_i = zeros(P.Ne+P.Ni,1);
            EV = lkd_events([1 2], 40, 60, 20, 8);
            REC = lkd_rec(P, pop, [], 'bin_ms', 100, 'windows', [0 600]);
            [~, Rf] = lkd_core(S, setfield(P,'T',600), EV, pop, REC);
            [~, Rs] = lkd_core_strict(S, setfield(P,'T',600), EV, pop, REC);
            a = sortrows(Rf.raster', [2 1]); b = sortrows(Rs.raster', [2 1]);
            ea = a(a(:,2) <= 20, :); eb = b(b(:,2) <= 20, :);
            tc.verifyEqual(ea, eb, 'AbsTol', 1e-9, 'first 20 ms must be identical');
            tc.verifyEqual(size(a,1), size(b,1), 'RelTol', 0.10, 'total spike counts must agree within 10%');
        end
    end
end
