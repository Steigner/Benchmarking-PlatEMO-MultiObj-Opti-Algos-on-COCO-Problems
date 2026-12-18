% Indicators of the AA configurations (ADNE, DA, ARS min, MTW in the appendix table).
% Reads every sheet (one per feature set and k) of results_AA_excel/AA_Algorithms.xlsx
% written by archetypal_analysis.py; columns 4:end are the weights Weight_Arch0..k-1.
%   ADNE    = mean over algorithms of the weight entropy divided by log(k)
%   DA      = share of algorithms with a weight > 0.5
%   MTW     = mean over algorithms of their largest weight
%   ARS min = smallest mean weight of an archetype
clear; clc; clf;
fn = 'results_AA_excel/AA_Algorithms.xlsx';
shts = sheetnames(fn);
nr_sheets = numel(shts);
ents = zeros(nr_sheets,1);
props_max = zeros(nr_sheets,1);
props_min = zeros(nr_sheets,1);
props_dom = zeros(nr_sheets,1);
for i = 1:nr_sheets
    tbl = readtable(fn, 'Sheet', shts(i));
    temp = tbl{:,4:end};
    nr_buckets = size(temp,2);
    B = arrayfun(@(x) f_entropy(x), temp) / log(nr_buckets);
    ents(i) = mean(sum(B,2));
    props_dom(i) = sum(sum(temp > 0.5)) / size(temp,1);
    props_max(i) = mean(max(temp,[],2));
    props_min(i) = min(mean(temp));
end
disp(table(shts, ents, props_dom, props_min, props_max, ...
    'VariableNames', {'Sheet','ADNE','DA','ARS_min','MTW'}))

tiledlayout(1,2,"TileSpacing","compact","Padding","compact")
nexttile
hold on
scatter(props_dom, ents)
text(props_dom, ents, shts')
grid on;
xlabel('proportion of dominant algs')
ylabel('relative entropy')
nexttile
hold on
scatter(props_max, ents)
text(props_max, ents, shts')
grid on;
xlabel('mean max proportion')
ylabel('relative entropy')

function val = f_entropy(x)
if x == 0
    val = 0;
else
    val = -x*log(x);
end
end
