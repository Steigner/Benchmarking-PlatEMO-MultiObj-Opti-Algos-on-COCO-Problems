function script_screening(stage,algorithms)
%script_screening - Screening of the multiobjective algorithms of PlatEMO
%before the main experiment (Section 3.1 of the paper).
%
%   script_screening(stage) runs one stage of the screening, or writes the
%   screening log:
%
%   stage          D    budget    an algorithm passes the stage if it raises no
%                                 error on any function and its runtime is
%   'prescreen1'   20   10*D      at most 1 s on each function
%   'prescreen2'   40   100*D     at most 10 s on each function
%   'speed_test'   40   1000*D    on average less than 10 times that of NSGA-II
%   'log'          writes screening/platemo_screening_log.csv
%
%   In each stage, every algorithm is run once on f11, f37 and f90 of
%   bbob-biobj-ext (instance 1) by script_run_experiment_extended.
%   prescreen1 runs all algorithms in "Algorithms/Multi-objective
%   optimization"; each later stage runs the algorithms that passed the
%   previous stage, together with those admitted by hand (cfg.admitted).
%
%   script_screening(stage,algorithms) runs the stage only for the given
%   algorithms (cell array of class names, e.g. {'NSGAII','SPEA2'}).
%
%   Run it from this folder, after setup_BBOB.m, and run each stage in one
%   MATLAB session (see Runtime below). The runtimes are saved after each
%   algorithm in screening/<stage>.mat. When a stage is run again, the
%   algorithms already in the file are skipped. An algorithm is entered in
%   the file before its first run, so an algorithm whose runs were
%   interrupted (e.g. with Ctrl+C because it hung) is skipped as well and
%   keeps no runtimes ('no_result' in the log).
%
%   Runtime: the value of the global variable t after the run.
%   calcobj_BBOB starts the MATLAB stopwatch (tic) in Initialization() and
%   sets t = toc after each evaluation, so t is the time from the last call
%   of Problem.Initialization() to the last evaluation, without the set-up
%   of PlatEMO and COCO. This script does not call tic itself. Algorithms
%   that never call Problem.Initialization() (they sample their initial
%   solutions themselves, e.g. by Latin hypercube sampling) do not restart
%   the stopwatch, so their t also contains the time since the last
%   Initialization() of an earlier run in the same MATLAB session.
%
%   The original script of the screening was not preserved. This script
%   was reconstructed from the code in this folder and from the published
%   log (experimental_setup/platemo_screening_log.csv): with the runtimes
%   of the log, script_screening('log') writes the same table.

    %% Settings
    cfg.fids     = [11 37 90];
    cfg.instance = 1;
    cfg.stages   = struct('name', {'prescreen1','prescreen2','speed_test'}, ...
                          'dim',  {20, 40, 40}, ...
                          'mult', {10, 100, 1000}, ...   % budget = mult*D evaluations
                          'limit',{1, 10, 10});          % s on each function; speed_test: ratio to NSGA-II
    cfg.reference = 'NSGAII';
    cfg.folder    = 'screening';

    % Algorithms admitted to a stage by hand although they did not meet
    % the rule of the previous stage, with the note for the log
    cfg.admitted = {
        'GCNMOEA', 'prescreen2', 'admitted to prescreen2 despite a runtime above 1 s on f90 in prescreen1'
        'CTAEA',   'speed_test', 'admitted to the speed test despite a runtime above 10 s on f11 in prescreen2'
        'NNIA',    'speed_test', 'error on f90 in prescreen2, nevertheless admitted to the speed test, which it passed'
        };
    % Algorithms that passed the screening but were excluded after the
    % full experiment (Section 3.2 of the paper)
    cfg.excluded      = {'AGEII','ENSMOEAD','IMMOEA','IMMOEAD','MaOEARD','NNIA','SSCEA','TriMOEATAR'};
    cfg.excluded_note = 'excluded after the full experiment (code error or time limit)';

    %% Run a stage or write the log
    if ~isfolder(cfg.folder)
        mkdir(cfg.folder);
    end
    meta = algorithm_list();
    if strcmp(stage,'log')
        write_log(meta,cfg);
        return;
    end
    k = find(strcmp({cfg.stages.name},stage));
    if isempty(k)
        error('Unknown stage "%s".',stage);
    end
    if nargin < 2
        if k == 1
            algorithms = meta.algorithm;
        else
            algorithms = admitted_to(k,meta,cfg);
        end
    end
    run_stage(cfg.stages(k),cellstr(algorithms),cfg);
end

function meta = algorithm_list()
% Class name, folder, year and labels of each algorithm, in the order of
% dir(), read as in script_get_alg_classes.m

    folder = fullfile('Algorithms','Multi-objective optimization');
    d      = dir(folder);
    d      = d([d.isdir] & ~startsWith({d.name},'.'));
    n      = length(d);
    meta   = struct('algorithm',{cell(n,1)},'platemo_name',{cell(n,1)},'year',{cell(n,1)},'platemo_tags',{cell(n,1)});
    for i = 1 : n
        name = d(i).name(~ismember(d(i).name,'-&+ '));
        switch name     % class names that differ from the folder names
            case 'RGAM12'
                name = 'RGA_M1_2';
            case 'RGAM22'
                name = 'RGA_M2_2';
            case 'EMSAEA'
                name = 'EM_SAEA';
        end
        header = readlines(fullfile(folder,d(i).name,[name '.m']));
        labels = regexp(char(header(2)),'<[^>]*>','match');     % e.g. % <2002> <multi> <real/integer>
        isyear = ~cellfun(@isempty,regexp(labels,'^<\d+>$','once'));
        meta.algorithm{i}    = name;
        meta.platemo_name{i} = d(i).name;
        meta.year{i}         = erase(strjoin(labels(isyear),''),{'<','>'});
        meta.platemo_tags{i} = strjoin(labels(~isyear),' ');
    end
end

function run_stage(s,algorithms,cfg)
% Run each algorithm once on each function and save the runtimes

    global t    % runtime of the last run, set by calcobj_BBOB

    file = fullfile(cfg.folder,[s.name '.mat']);
    R    = load_stage(file);
    for i = 1 : length(algorithms)
        alg = algorithms{i};
        if ismember(alg,R.algorithm)
            fprintf('%s: already in %s, skipped\n',alg,file);
            continue;
        end
        j = length(R.algorithm) + 1;
        R.algorithm{j,1} = alg;
        R.runtime(j,:)   = NaN;      % NaN: no runtime
        R.failed(j,:)    = false;
        R.message(j,:)   = {''};
        save(file,'R');
        for f = 1 : length(cfg.fids)
            t = NaN;
            try
                script_run_experiment_extended(alg,cfg.fids(f),cfg.instance,s.dim,s.mult);
                R.runtime(j,f) = t;
                fprintf('%s: %s on f%d, D = %d: %.7f s\n',s.name,alg,cfg.fids(f),s.dim,t);
            catch err
                R.failed(j,f)  = true;
                R.message{j,f} = err.message;
                fprintf('%s: %s on f%d, D = %d: error: %s\n',s.name,alg,cfg.fids(f),s.dim,err.message);
            end
        end
        save(file,'R');
    end
end

function R = load_stage(file)
% Runtimes of one stage: row i belongs to algorithm R.algorithm{i}, column
% f to function cfg.fids(f)

    if isfile(file)
        S = load(file,'R');
        R = S.R;
    else
        R = struct('algorithm',{cell(0,1)},'runtime',zeros(0,3),'failed',false(0,3),'message',{cell(0,3)});
    end
end

function pass = passed(R,k,cfg)
% Which algorithms in R passed stage k according to the rule

    s    = cfg.stages(k);
    pass = ~any(R.failed,2);
    if strcmp(s.name,'speed_test')
        pass = pass & mean(R.runtime,2)/reference_runtime(R,cfg) < s.limit;
    else
        pass = pass & all(R.runtime <= s.limit,2);    % NaN (no runtime) fails
    end
end

function ref = reference_runtime(R,cfg)
% Mean speed-test runtime of NSGA-II

    i = strcmp(R.algorithm,cfg.reference);
    if ~any(i) || any(R.failed(i,:)) || any(isnan(R.runtime(i,:)))
        error('The speed test needs the runtimes of %s.',cfg.reference);
    end
    ref = mean(R.runtime(i,:));
end

function algorithms = admitted_to(k,meta,cfg)
% Algorithms that passed stage k-1 or were admitted to stage k by hand,
% in the order of meta

    R          = load_stage(fullfile(cfg.folder,[cfg.stages(k-1).name '.mat']));
    by_hand    = cfg.admitted(strcmp(cfg.admitted(:,2),cfg.stages(k).name),1);
    algorithms = meta.algorithm(ismember(meta.algorithm,[R.algorithm(passed(R,k-1,cfg));by_hand]));
end

function write_log(meta,cfg)
% Write the outcome of the screening of all algorithms to a CSV file

    stages = cfg.stages;
    ns     = length(stages);
    nf     = length(cfg.fids);
    R      = cell(1,ns);
    P      = cell(1,ns);
    for k = 1 : ns
        R{k} = load_stage(fullfile(cfg.folder,[stages(k).name '.mat']));
        P{k} = passed(R{k},k,cfg);
    end
    ref = reference_runtime(R{ns},cfg);

    [~,order] = sort(lower(meta.algorithm));
    n         = length(order);
    runtimes  = repmat({''},n,ns*nf);
    ratio     = repmat({''},n,1);
    outcome   = cell(n,1);
    removed   = repmat({''},n,1);
    final     = zeros(n,1);
    note      = repmat({''},n,1);
    for i = 1 : n
        alg   = meta.algorithm{order(i)};
        notes = {};
        last  = 0;      % last stage in which the algorithm was run
        for k = 1 : ns
            j = find(strcmp(R{k}.algorithm,alg));
            if isempty(j)
                break;
            end
            last = k;
            for f = 1 : nf
                if R{k}.failed(j,f)
                    runtimes{i,(k-1)*nf+f} = 'error';
                elseif ~isnan(R{k}.runtime(j,f))
                    runtimes{i,(k-1)*nf+f} = regexprep(sprintf('%.7f',R{k}.runtime(j,f)),'\.?0+$','');
                end
            end
            if k == ns && ~any(R{k}.failed(j,:))
                ratio{i} = sprintf('%.3f',mean(R{k}.runtime(j,:))/ref);
            end
        end
        if last == 0 || all(cellfun(@isempty,runtimes(i,1:nf)))
            outcome{i} = 'no_result';
            removed{i} = stages(1).name;
            notes{end+1} = sprintf('no runtime recorded in %s',stages(1).name); %#ok<AGROW>
        else
            j = strcmp(R{last}.algorithm,alg);
            if last == ns && P{last}(j)
                outcome{i} = 'passed';
            else
                if any(R{last}.failed(j,:))
                    outcome{i} = 'failed';
                else
                    outcome{i} = 'too_slow';
                end
                removed{i} = stages(last).name;
                if last < ns && P{last}(j)
                    error('%s passed %s but was not run in %s.',alg,stages(last).name,stages(last+1).name);
                end
            end
        end
        h = strcmp(cfg.admitted(:,1),alg);
        if any(h)
            notes{end+1} = cfg.admitted{h,3}; %#ok<AGROW>
        end
        if strcmp(outcome{i},'passed')
            if ismember(alg,cfg.excluded)
                removed{i} = 'full_experiment';
                notes{end+1} = cfg.excluded_note; %#ok<AGROW>
            else
                final(i) = 1;
            end
        end
        note{i} = strjoin(notes,'; ');
    end

    names = cell(1,ns*nf);
    for k = 1 : ns
        for f = 1 : nf
            names{(k-1)*nf+f} = sprintf('%s_f%d_s',stages(k).name,cfg.fids(f));
        end
    end
    header = [{'algorithm','platemo_name','year','platemo_tags'},names, ...
              {'speed_test_ratio_to_nsgaii','screening_outcome','removed_at','in_final_129','note'}];
    C = [meta.algorithm(order),meta.platemo_name(order),meta.year(order),meta.platemo_tags(order), ...
         runtimes,ratio,outcome,removed,cellstr(num2str(final)),note];
    file = fullfile(cfg.folder,'platemo_screening_log.csv');
    fid  = fopen(file,'w');
    fprintf(fid,'%s\n',strjoin(header,','));
    for i = 1 : n
        fprintf(fid,'%s\n',strjoin(cellfun(@csv_field,C(i,:),'UniformOutput',false),','));
    end
    fclose(fid);
    fprintf('%d algorithms: %d passed (%d in the final portfolio), %d failed, %d too slow, %d without result\n', ...
            n,sum(strcmp(outcome,'passed')),sum(final),sum(strcmp(outcome,'failed')),sum(strcmp(outcome,'too_slow')),sum(strcmp(outcome,'no_result')));
    fprintf('Saved %s\n',file);
end

function s = csv_field(s)
% Quote a CSV field if it contains a comma or a quotation mark

    if any(s == ',' | s == '"')
        s = ['"' strrep(s,'"','""') '"'];
    end
end
