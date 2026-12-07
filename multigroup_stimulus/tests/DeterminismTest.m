classdef DeterminismTest < matlab.unittest.TestCase
    % A fixed seed must give bit-identical results on every run, whatever the thread count or scheduling.
    % This is the race detector for the thread pool and the parallel phases.
    properties (TestParameter)
        build = {'lkd_core','lkd_core_strict'};
        nthreads = {1, 3, 8, 16};
    end
    methods (Test)
        function repeatable(tc, build, nthreads)
            P = lkd_params('Ne',400,'Ni',100,'t_estdp_on',20,'t_istdp_on',20,'jee0',6,'nthreads',nthreads);
            [W, pop] = lkd_make_network(P, 2); REC = lkd_rec(P, pop, [], 'bin_ms', 50, 'wrec_ms', 50, 'windows', [0 150]);
            EV = lkd_events([1 2 3], 30, 40, 10, 8);
            f = str2func(build);
            S = lkd_init_state(W, P, 9);
            [S0, R0] = f(S, setfield(P,'T',150), EV, pop, REC);
            tc.verifyGreaterThan(sum(S0.ns), 300, 'network too quiet to be informative');
            nbad = 0;
            for i = 1:100
                [S1, R1] = f(S, setfield(P,'T',150), EV, pop, REC);
                if ~isequal(S1.ns, S0.ns) || ~isequal(S1.W, S0.W) || ~isequal(R1.raster, R0.raster) || ~isequal(S1.v, S0.v), nbad = nbad + 1; end
            end
            tc.verifyEqual(nbad, 0, sprintf('%d of 100 repeats differed from the first run', nbad));
        end
        function results_independent_of_thread_count(tc)
            P = lkd_params('Ne',400,'Ni',100,'t_estdp_on',20,'t_istdp_on',20,'jee0',6);
            [W, pop] = lkd_make_network(P, 2); REC = lkd_rec(P, pop, [], 'bin_ms', 50);
            S = lkd_init_state(W, P, 9); EV = lkd_events([1 2 3], 30, 40, 10, 8);
            [Sa, ~] = lkd_core_strict(S, setfield(setfield(P,'T',150),'nthreads',1), EV, pop, REC);
            [Sb, ~] = lkd_core_strict(S, setfield(setfield(P,'T',150),'nthreads',8), EV, pop, REC);
            tc.verifyEqual(Sa.W, Sb.W); tc.verifyEqual(Sa.ns, Sb.ns);
        end
    end
end
