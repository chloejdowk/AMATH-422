function build_mex()
%BUILD_MEX  Compile lkd_core.c into lkd_core (used for training) and lkd_core_strict (used by the tests).
%   Needs a C compiler (macOS: Xcode command line tools; Linux: gcc). Windows is not supported.
here = fileparts(mfilename('fullpath')); src = fullfile(here, 'lkd_core.c');
assert(~ispc, 'lkd_core.c uses POSIX threads; build on macOS or Linux.');
builds = {'lkd_core', {}; 'lkd_core_strict', {'-DLKD_STRICT'}};
for k = 1:size(builds, 1)
    name = builds{k, 1}; defs = builds{k, 2};
    try
        % -ffp-contract=off keeps floating-point operations unfused, so results match across builds
        mex('-outdir', here, '-output', name, 'CFLAGS=$CFLAGS -O2 -ffp-contract=off', 'LDFLAGS=$LDFLAGS -pthread', defs{:}, src);
    catch err
        if ~ismac, rethrow(err); end
        warning('mex failed (%s). Calling clang directly.', strtrim(err.message));
        out = fullfile(here, [name '.' mexext]);
        cmd = sprintf(['clang -O2 -ffp-contract=off -bundle -undefined dynamic_lookup -DMATLAB_MEX_FILE ' ...
            '-DMATLAB_DEFAULT_RELEASE=R2017b %s -I"%s" -L"%s" -lmex -lmx -o "%s" "%s"'], strjoin(defs), ...
            fullfile(matlabroot, 'extern', 'include'), fullfile(matlabroot, 'bin', computer('arch')), out, src);
        assert(system(cmd) == 0, 'clang build of %s failed', name);
    end
end
rehash;
end
