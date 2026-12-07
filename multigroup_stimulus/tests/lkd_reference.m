function [S, spk] = lkd_reference(S, P, T, EV, PAT)
%LKD_REFERENCE  Slow, dense, verbatim MATLAB translation of the loop in sim.jl (1-based like Julia).
%   Used ONLY to test the fast MEX core on small networks. Same inputs/outputs as lkd_core
%   (S.expstream supplies the Exp(1) draws so both implementations see identical randomness).
%   spk: nspikes x 2 [neuron, time].
Ne = P.Ne; Ni = P.Ni; Ncells = Ne + Ni; dt = P.dt;
eL = Ne + (P.quirk_julia == 0);   % sim.jl's 'cc < Ne' becomes 'cc < eL': eL = Ne (quirk kept) or Ne+1 (fixed, i.e. cc <= Ne)
weights = full(S.W);
v = S.v; vth = S.vth; wadapt = S.wadapt; lastSpike = S.lastSpike; trace_istdp = S.trace;
u_vstdp = S.u; v_vstdp = S.vb; x_vstdp = S.x;
xerise = S.xer; xedecay = S.xed; xirise = S.xir; xidecay = S.xid;
forwardInputsEPrev = S.fE; forwardInputsIPrev = S.fI;
nextx = S.nextx; rx = S.rx; ns = S.ns; sumwee0 = S.sumwee0; Nee = S.Nee;
es = S.expstream; ei = S.expstream_i;
Nsteps = round(T / dt); tt0 = S.tt; inormalize = round(P.dtnormalize / dt);
spk = zeros(0, 2); evp = 1;
for k = 1:Nsteps
    tt = tt0 + k; t = dt * tt; tprev = dt * (tt - 1);
    forwardInputsE = zeros(Ncells, 1); forwardInputsI = zeros(Ncells, 1);
    % stimulation
    while evp <= size(EV, 1) && EV(evp, 1) <= t
        if EV(evp, 1) > tprev
            ipop = EV(evp, 2);
            for ii = 1:size(PAT, 2)
                if PAT(ipop, ii) == -1, break; end
                rx(PAT(ipop, ii)) = rx(PAT(ipop, ii)) + EV(evp, 3);
            end
        end
        evp = evp + 1;
    end
    % normalization
    if P.norm_on && mod(tt, inormalize) == 0
        for cc = 1:Ne
            sumwee = 0.;
            for dd = 1:Ne, sumwee = sumwee + weights(dd, cc); end
            for dd = 1:Ne
                if weights(dd, cc) > 0.
                    weights(dd, cc) = weights(dd, cc) - (sumwee - sumwee0(cc)) / Nee(cc);
                    if weights(dd, cc) < P.jeemin, weights(dd, cc) = P.jeemin;
                    elseif weights(dd, cc) > P.jeemax, weights(dd, cc) = P.jeemax; end
                end
            end
        end
    end
    spiked = false(Ncells, 1);
    for cc = 1:Ncells
        trace_istdp(cc) = trace_istdp(cc) - dt * trace_istdp(cc) / P.tauy;
        while t > nextx(cc)
            ei(cc) = ei(cc) + 1; nextx(cc) = nextx(cc) + es(ei(cc), cc) / rx(cc);
            if cc < eL, forwardInputsEPrev(cc) = forwardInputsEPrev(cc) + P.jex;
            else, forwardInputsEPrev(cc) = forwardInputsEPrev(cc) + P.jix; end
        end
        xerise(cc) = xerise(cc) + (-dt * xerise(cc) / P.tauerise + forwardInputsEPrev(cc));
        xedecay(cc) = xedecay(cc) + (-dt * xedecay(cc) / P.tauedecay + forwardInputsEPrev(cc));
        xirise(cc) = xirise(cc) + (-dt * xirise(cc) / P.tauirise + forwardInputsIPrev(cc));
        xidecay(cc) = xidecay(cc) + (-dt * xidecay(cc) / P.tauidecay + forwardInputsIPrev(cc));
        if cc < eL
            vth(cc) = vth(cc) + dt * (P.vth0 - vth(cc)) / P.tauth;
            wadapt(cc) = wadapt(cc) + dt * (P.aw_adapt * (v(cc) - P.vleake) - wadapt(cc)) / P.tauw_adapt;
            u_vstdp(cc) = u_vstdp(cc) + dt * (v(cc) - u_vstdp(cc)) / P.tauu;
            v_vstdp(cc) = v_vstdp(cc) + dt * (v(cc) - v_vstdp(cc)) / P.tauv;
            x_vstdp(cc) = x_vstdp(cc) - dt * x_vstdp(cc) / P.taux;
        end
        if t > (lastSpike(cc) + P.taurefrac)
            ge = (xedecay(cc) - xerise(cc)) / (P.tauedecay - P.tauerise);
            gi = (xidecay(cc) - xirise(cc)) / (P.tauidecay - P.tauirise);
            if cc < eL
                dv = (P.vleake - v(cc) + P.deltathe * exp((v(cc) - vth(cc)) / P.deltathe)) / P.taue + ge * (P.erev - v(cc)) / P.C + gi * (P.irev - v(cc)) / P.C - wadapt(cc) / P.C;
                v(cc) = v(cc) + dt * dv;
                if v(cc) > P.vpeak, spiked(cc) = true; wadapt(cc) = wadapt(cc) + P.bw_adapt; end
            else
                dv = (P.vleaki - v(cc)) / P.taui + ge * (P.erev - v(cc)) / P.C + gi * (P.irev - v(cc)) / P.C;
                v(cc) = v(cc) + dt * dv;
                if v(cc) > P.vth0, spiked(cc) = true; end
            end
            if spiked(cc)
                v(cc) = P.vre; lastSpike(cc) = t; ns(cc) = ns(cc) + 1; spk(end+1, :) = [cc, t]; %#ok<AGROW>
                trace_istdp(cc) = trace_istdp(cc) + 1.;
                if cc < eL, x_vstdp(cc) = x_vstdp(cc) + 1. / P.taux; end
                if cc < eL, vth(cc) = P.vth0 + P.ath; end
                for dd = 1:Ncells
                    if cc <= Ne
                        if P.recurE, forwardInputsE(dd) = forwardInputsE(dd) + weights(cc, dd); end
                    else
                        forwardInputsI(dd) = forwardInputsI(dd) + weights(cc, dd);
                    end
                end
            end
        end
        % iSTDP
        if spiked(cc) && P.istdp_on && (t > P.t_istdp_on)
            if cc < eL
                for dd = (Ne+1):Ncells
                    if weights(dd, cc) == 0., continue; end
                    weights(dd, cc) = weights(dd, cc) + P.eta * trace_istdp(dd);
                    if weights(dd, cc) > P.jeimax, weights(dd, cc) = P.jeimax; end
                end
            else
                for dd = 1:Ne
                    if weights(cc, dd) == 0., continue; end
                    weights(cc, dd) = weights(cc, dd) + P.eta * (trace_istdp(dd) - 2 * P.r0vec(dd) * P.tauy);
                    if weights(cc, dd) > P.jeimax, weights(cc, dd) = P.jeimax;
                    elseif weights(cc, dd) < P.jeimin, weights(cc, dd) = P.jeimin; end
                end
            end
        end
        % LTD
        if spiked(cc) && P.estdp_on && (t > P.t_estdp_on) && (cc < eL)
            for dd = 1:Ne
                if weights(cc, dd) == 0., continue; end
                if u_vstdp(dd) > P.thetaltd
                    weights(cc, dd) = weights(cc, dd) - P.altd * (u_vstdp(dd) - P.thetaltd);
                    if weights(cc, dd) < P.jeemin, weights(cc, dd) = P.jeemin; end
                end
            end
        end
        % LTP
        if P.estdp_on && (t > P.t_estdp_on) && (cc < eL) && (v(cc) > P.thetaltp) && (v_vstdp(cc) > P.thetaltd)
            for dd = 1:Ne
                if weights(dd, cc) == 0., continue; end
                weights(dd, cc) = weights(dd, cc) + dt * P.altp * x_vstdp(dd) * (v(cc) - P.thetaltp) * (v_vstdp(cc) - P.thetaltd);
                if weights(dd, cc) > P.jeemax, weights(dd, cc) = P.jeemax; end
            end
        end
    end
    forwardInputsEPrev = forwardInputsE; forwardInputsIPrev = forwardInputsI;
end
S.W = sparse(weights); S.v = v; S.vth = vth; S.wadapt = wadapt; S.lastSpike = lastSpike; S.trace = trace_istdp;
S.u = u_vstdp; S.vb = v_vstdp; S.x = x_vstdp; S.xer = xerise; S.xed = xedecay; S.xir = xirise; S.xid = xidecay;
S.fE = forwardInputsEPrev; S.fI = forwardInputsIPrev; S.nextx = nextx; S.rx = rx; S.ns = ns;
S.tt = tt0 + Nsteps; S.expstream_i = ei;
end
