function [S, R] = lkd_run(S, P, T, EV, PAT, REC)
%LKD_RUN  Advance the network by T ms. S and returned S include W (sparse) and all neuron state.
if nargin < 4 || isempty(EV), EV = zeros(0, 3); end
if nargin < 5 || isempty(PAT), PAT = -ones(1, 1); end
P.T = T;
[S, R] = lkd_core(S, P, EV, PAT, REC);
end
