function D = mg_paths(S)
%MG_PATHS  Folders of one experiment; also puts the simulator on the MATLAB path.
D.root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(D.root, 'simulator'));
D.results = fullfile(D.root, 'results', S.experiment);
D.derived = fullfile(D.results, 'derived');
D.authors = fullfile(D.root, 'results', 'authors');
D.fig = fullfile(D.root, 'figures', S.experiment, 'matlab');
for f = {D.derived, D.authors, D.fig}
    if ~exist(f{1}, 'dir'), mkdir(f{1}); end
end
end
