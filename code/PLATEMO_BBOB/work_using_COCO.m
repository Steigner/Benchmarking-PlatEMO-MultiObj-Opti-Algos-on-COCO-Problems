clear;clc;close all;

addpath("coco-experiment/build/matlab/");

func_nr = 50;

%multiplier for number of maximum function evaluations
max_evals_mult = 1e5;

%algorithm name, all text in the example needs to use char arrays, not strings
alg_str = 'rand';

%set up the suite
suite_name = 'bbob-biobj';
suite = cocoCall('cocoSuite', suite_name,'', strcat('function_indices: ',num2str(func_nr)));

%set up the observer that logs the progress and saves it in a specified directory
observer_name = suite_name;
str_folder = strcat('result_folder: ',alg_str,'_on_');
str_alg_name = strcat(' algorithm_name: ',alg_str);
observer_options = strcat(str_folder, suite_name, str_alg_name);
observer = cocoObserver(observer_name, observer_options);

%sweep over the problems in the suite, optimize with a custom_optimizer
iter = 1;
while true
    problem = cocoSuiteGetNextProblem(suite, observer);
    if ~cocoProblemIsValid(problem)
        break;
    end
    dim = cocoProblemGetDimension(problem);
    max_evals = dim*max_evals_mult;
    lb = cocoProblemGetSmallestValuesOfInterest(problem);
    ub = cocoProblemGetLargestValuesOfInterest(problem);
    x0 = cocoProblemGetInitialSolution(problem);
    fun = @(x) cocoEvaluateFunction(problem,x);
    tic
    [x_best,val_best] = custom_optimizer(fun,[],lb,ub,max_evals);
    t = toc
    ts(iter) = t;
    iter = iter + 1;
end

cocoObserverFree(observer);
cocoSuiteFree(suite);

%simple random search implementation
function [x_best,val_best] = custom_optimizer(fun,x0,lb,ub,max_evals)
    n = length(lb);
    delta = ub - lb;
    val_best = Inf;
    x_best = Inf*ones(1,n);
    for i= 1:max_evals
        if i==1 && ~isempty(x0)
            x = x0;
        else
            x = lb + rand(1,n) .* delta;
        end
        val = fun(x);
        if val < val_best
            val_best = val;
            x_best = x;
        end
    end
end
