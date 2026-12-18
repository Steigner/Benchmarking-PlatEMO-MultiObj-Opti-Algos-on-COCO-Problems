function script_run_experiment_extended(alg_name,fid,instance,dimension,max_evals_mult)

global lb ub x0 fun dim;

func_nr = fid;

addpath("coco-experiment/build/matlab/");

%multiplier for number of maximum function evaluations

%algorithm name, all text in the example needs to use char arrays, not strings
alg_str = char(alg_name);

N =100; % pop size

%set up the suite
suite_name = 'bbob-biobj-ext';
suite = cocoCall('cocoSuite', suite_name,'', strcat('function_indices: ',num2str(func_nr),' instance_indices: ',num2str(instance),' dimensions: ',num2str(dimension)));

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
    platemo('algorithm',str2func(alg_name),'problem',@calcobj_BBOB,'N',N,'maxFE',max_evals);
    iter = iter + 1;
end

cocoObserverFree(observer);
cocoSuiteFree(suite);

end

