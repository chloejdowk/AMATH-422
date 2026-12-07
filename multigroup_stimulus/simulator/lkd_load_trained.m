function [W, popmembers] = lkd_load_trained(path)
%LKD_LOAD_TRAINED  Load trained.h5 shipped with the original code. W(pre,post) sparse, popmembers padded -1.
assert(nargin == 1 && exist(path, 'file') == 2, 'trained.h5 not found; see README (optional authors'' network)');
W = sparse(double(h5read(path, '/data/weights')));
popmembers = double(h5read(path, '/data/popmembers'));
end
