function export_for_python(S)
%EXPORT_FOR_PYTHON  Small files that let the Python figures match MATLAB: colormap and the neurons of the graph panel.
D = mg_paths(S);
writematrix(parula(256), fullfile(D.derived, 'parula.csv'));
L = load(fullfile(D.results, 'multi', 'init.mat'), 'pop');
writematrix(graph_sample(L.pop), fullfile(D.derived, 'graph_sample.csv'));
end
