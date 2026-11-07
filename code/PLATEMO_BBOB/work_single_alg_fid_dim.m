%script to run experiment for single algorithm,function,dimension
%combination
clear;clc;close all;

alg = "NSGAII";
dim = 40;
ins = 1;
fid = 15;
max_evals_mult = 1e2;

%single instance
%script_run_experiment_extended(alg,fid,ins,dim,max_evals_mult);

%all instances
script_run_experiment_extended_all_ins(alg,fid,dim,max_evals_mult)