classdef calcobj_BBOB < PROBLEM
% <2021> <multi> <binary> <large/none> <expensive/none> <sparse/none>
% The community detection problem
% dataNo --- 1 --- Number of dataset

%------------------------------- Reference --------------------------------
% Y. Tian, C. Lu, X. Zhang, K. C. Tan, and Y. Jin, Solving large-scale
% multi-objective optimization problems with sparse optimal solutions via
% unsupervised neural networks, IEEE Transactions on Cybernetics, 2021,
% 51(6): 3115-3128.
%------------------------------- Copyright --------------------------------
% Copyright (c) 2024 BIMK Group. You are free to use the PlatEMO for
% research purposes. All publications which use this platform or any code
% in the platform should acknowledge the use of "PlatEMO" and reference "Ye
% Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB Platform
% for Evolutionary Multi-Objective Optimization [Educational Forum], IEEE
% Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

    methods
    	%% Default settings of the problem
        function Setting(obj)
            % Problem info
            global lb ub dim;
            obj.M = 2;
            obj.D = dim;
            obj.lower = lb;
            obj.upper = ub;
            obj.encoding = [1 + zeros(1,dim)]; %all real
            % Maximum and minimum objective values for normalization
        end
        %% Random initialization
        function Population = Initialization(obj,N)
        %Initialization - Generate multiple initial solutions.
        %
        %   P = obj.Initialization() randomly generates the decision
        %   variables of obj.N solutions and returns the SOLUTION objects.
        %
        %   P = obj.Initialization(N) generates N solutions.
        %
        %   This function is usually called at the beginning of algorithms.
        %
        %   Example:
        %       Population = Problem.Initialization()
        global x0;
            tic;
            if nargin < 2
            	N = obj.N;
            end
            PopDec = zeros(N,obj.D);
            Type   = arrayfun(@(i)find(obj.encoding==i),1:5,'UniformOutput',false);
            if ~isempty(Type{1})        % Real variables
                %PopDec(:,Type{1}) = unifrnd(repmat(obj.lower(Type{1}),N,1),repmat(obj.upper(Type{1}),N,1));
                PopDec(:,Type{1}) = unifrnd(repmat(obj.lower(Type{1}),N,1),repmat(obj.upper(Type{1}),N,1))/20; %only -5,5 instead of -100,100
            end
            if ~isempty(Type{2})        % Integer variables
                PopDec(:,Type{2}) = round(unifrnd(repmat(obj.lower(Type{2}),N,1),repmat(obj.upper(Type{2}),N,1)));
            end
            if ~isempty(Type{3})        % Label variables
                PopDec(:,Type{3}) = round(unifrnd(repmat(obj.lower(Type{3}),N,1),repmat(obj.upper(Type{3}),N,1)));
            end
            if ~isempty(Type{4})        % Binary variables
                PopDec(:,Type{4})  = logical(randi([0,1],N,length(Type{4})));
                obj.lower(Type{4}) = 0;
                obj.upper(Type{4}) = 1;
            end
            if ~isempty(Type{5})        % Permutation variables
                [~,PopDec(:,Type{5})] = sort(rand(N,length(Type{5})),2);
                obj.lower(Type{5})    = 1;
                obj.upper(Type{5})    = length(Type{5});
            end
            PopDec(1,:) = x0;
            Population = obj.Evaluation(PopDec);
        end

        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            global fun t;
            PopObj = zeros(size(PopDec,1),obj.M);
            for i = 1 : size(PopObj,1)
                C = PopDec(i,:);
                [temp] = fun(C);
                PopObj(i,1) = temp(1);
                PopObj(i,2) = temp(2);
            end
            t = toc;
        end
        %% Display a population in the decision space
    end
end
