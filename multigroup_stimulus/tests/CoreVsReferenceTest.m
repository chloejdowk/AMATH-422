classdef CoreVsReferenceTest < matlab.unittest.TestCase
    % The sparse, multithreaded MEX core (STRICT arithmetic build) must agree bit-for-bit (to 1e-9)
    % with the verbatim dense translation of sim.jl.  The production build is tested in FastVsStrictTest.
    properties (TestParameter)
        variant = struct( ...
            'default',      struct('quirk_julia',1,'recurE',1,'estdp_on',1,'istdp_on',1,'norm_on',1), ...
            'noquirk',      struct('quirk_julia',0,'recurE',1,'estdp_on',1,'istdp_on',1,'norm_on',1), ...
            'nonrecurrent', struct('quirk_julia',1,'recurE',0,'estdp_on',1,'istdp_on',1,'norm_on',1), ...
            'noplasticity', struct('quirk_julia',1,'recurE',1,'estdp_on',0,'istdp_on',0,'norm_on',0), ...
            'nohomeostasis',struct('quirk_julia',1,'recurE',1,'estdp_on',1,'istdp_on',0,'norm_on',0));
    end
    methods (Test)
        function matches(tc, variant)
            f = fieldnames(variant); args = {};
            for i = 1:numel(f), args = [args, f{i}, variant.(f{i})]; end %#ok<AGROW>
            P = lkd_params('Ne',80,'Ni',20,'t_estdp_on',30,'t_istdp_on',30,'jee0',8,'rex',6,'rix',3, args{:});
            [W, pop] = lkd_make_network(P, 11);
            S = lkd_init_state(W, P, 5);
            rs = RandStream('mt19937ar','Seed',3); S.expstream = -log(rs.rand(4000, P.Ne+P.Ni)); S.expstream_i = zeros(P.Ne+P.Ni,1);
            EV = lkd_events([1 2], 40, 60, 20, 8);       % two stimulations
            REC = lkd_rec(P, pop, [], 'bin_ms', 50, 'wrec_ms', 50);
            T = 300;
            [Sc, Rc] = lkd_core_strict(setfield(S,'tt',S.tt), setfield(P,'T',T), EV, pop, REC);
            [Sr, spk] = lkd_reference(S, P, T, EV, pop);
            nspk = size(spk, 1);
            tc.verifyGreaterThan(nspk, 150, 'test network too quiet to be informative');
            tc.verifyEqual(size(Rc.raster,2), 0);                 % no windows requested
            tc.verifyEqual(Sc.ns, Sr.ns, 'spike counts differ');
            tc.verifyEqual(full(Sc.W), full(Sr.W), 'AbsTol', 1e-9, 'weights differ');
            tc.verifyEqual(Sc.v, Sr.v, 'AbsTol', 1e-8);
            tc.verifyEqual(Sc.xed, Sr.xed, 'AbsTol', 1e-8);
            tc.verifyEqual(Sc.expstream_i, Sr.expstream_i, 'random stream consumed differently');
            if P.estdp_on || P.istdp_on || P.norm_on
                tc.verifyGreaterThan(max(abs(full(Sr.W(:)) - full(W(:)))), 1e-3, 'plasticity never acted: test uninformative');
            end
        end
        function raster_and_binning(tc)
            P = lkd_params('Ne',80,'Ni',20,'jee0',8,'rex',6,'rix',3);
            [W, pop] = lkd_make_network(P, 11); S = lkd_init_state(W, P, 5);
            rs = RandStream('mt19937ar','Seed',3); S.expstream = -log(rs.rand(4000, P.Ne+P.Ni)); S.expstream_i = zeros(P.Ne+P.Ni,1);
            REC = lkd_rec(P, pop, [], 'bin_ms', 100, 'windows', [100 200]);
            [S2, R] = lkd_core_strict(S, setfield(P,'T',300), zeros(0,3), pop, REC); %#ok<ASGLU>
            [~, spk] = lkd_reference(S, P, 300, zeros(0,3), pop);
            inwin = spk(:,2) > 100 & spk(:,2) <= 200;
            tc.verifyEqual(sortrows(R.raster', [2 1]), sortrows(spk(inwin,:), [2 1]), 'AbsTol', 1e-9);
            % E/I counts per bin; bins are [b*bin, (b+1)*bin) in time since call start
            isE = spk(:,1) <= P.Ne;
            for b = 0:3
                m = spk(:,2) >= 100*b - 1e-9 & spk(:,2) < 100*(b+1) - 1e-9;
                tc.verifyEqual(R.Ecount(b+1), nnz(m & isE));
                tc.verifyEqual(R.Icount(b+1), nnz(m & ~isE));
            end
            % assembly-resolved counts: each spike of an E neuron counts once per assembly it belongs to
            tc.verifyEqual(sum(R.Acount(:)), sum(arrayfun(@(n) nnz(pop == n), spk(isE,1))));
        end
    end
end
