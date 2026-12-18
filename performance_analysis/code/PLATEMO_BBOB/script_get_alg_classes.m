clear;clc;close all;
addpath('Algorithms\Multi-objective optimization\');
all_alg_dirs = dir('Algorithms\Multi-objective optimization\');

row = 1;
T = table();

for i=3:length(all_alg_dirs)
    alg_dir_name = all_alg_dirs(i).name;
    alg_name = alg_dir_name(alg_dir_name ~= '-' & alg_dir_name ~= '&' & alg_dir_name ~= '+' & alg_dir_name ~= ' ');
    if strcmp(alg_name, 'RGAM12')
        alg_name = 'RGA_M1_2';
    end
    if strcmp(alg_name, 'RGAM22')
        alg_name = 'RGA_M2_2';
    end
    if strcmp(alg_name, 'EMSAEA')
        alg_name = 'EM_SAEA';
    end
    T{row,"name"} = string(alg_name);
    temp = readlines("Algorithms\Multi-objective optimization\"+alg_dir_name+"\"+alg_name+".m");
    line = temp(2,:); line_char = char(line);
    label_starts = regexp(line,"<");
    label_ends = regexp(line,">");
    for j=1:length(label_starts)
        labels = line_char(label_starts(j)+1:label_ends(j)-1);
        num_conversion = str2num(labels);
        if ~isempty(num_conversion)
            T{row,"year"} = num_conversion;
            continue;
        end
        backslash_positions = regexp(labels,'/');
        if isempty(backslash_positions)
            T{row,labels} = true;
        else
            sublabels = regexp(labels,'/','split');
            for ii=1:length(sublabels)
                sublabel = sublabels{ii};
                T{row,sublabel} = true;
            end
        end
    end
    row = row + 1;
end

save alg_multiobj_description.mat T;