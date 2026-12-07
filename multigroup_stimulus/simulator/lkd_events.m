function EV = lkd_events(pattern_ids, t0, dur, gap, rate)
%LKD_EVENTS  On/off events for a sequence of stimulus presentations.
%   pattern_ids: vector of pattern indices (rows of PAT), one per presentation, in order.
%   Presentation k is on during [t0+(k-1)*(dur+gap), t0+(k-1)*(dur+gap)+dur].
%   Returns nev x 3 [time, pattern, +/-rate], sorted by time (ties: off before on).
pattern_ids = pattern_ids(:);
n = numel(pattern_ids);
ton = t0 + (0:n-1)' * (dur + gap);
EV = [ton, pattern_ids, rate * ones(n, 1); ton + dur, pattern_ids, -rate * ones(n, 1)];
[~, ord] = sortrows([EV(:, 1), EV(:, 3)]);   % off (negative) before on at equal times
EV = EV(ord, :);
end
