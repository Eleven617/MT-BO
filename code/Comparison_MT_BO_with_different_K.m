clearvars;close all;clc;
addpath(genpath(cd));
batch_size = 10;
num_problems = 30;
s = strings(num_problems,2);
problem = 1;
for num_vari = [30,50,100]
    for name = {'Ackley','DixonPrice','Griewank','Levy','Michalewicz','Rastrigin','Rosenbrock','StyblinskiTang','SumSquares','Schwefel'}
        fun_name = char(name);
        [lower_bound,upper_bound,f_min] = Test_Function(fun_name,num_vari);
        load(strcat('result_MT_BO_K_D\MT_BO_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_MT_BO_K_D = max(fmin_record-f_min,eps);
        load(strcat('result_MT_BO\MT_BO_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_MT_BO = max(fmin_record-f_min,eps);
        load(strcat('result_MT_BO_K_4D\MT_BO_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_MT_BO_K_4D = max(fmin_record-f_min,eps);

        s(problem,1) = significant_test(fmin_MT_BO(end,:),fmin_MT_BO_K_D(end,:));
        s(problem,2) = significant_test(fmin_MT_BO(end,:),fmin_MT_BO_K_4D(end,:));

        fprintf('%d & %s & %0.2E %s & %0.2E & %0.2E %s %s\n',num_vari,fun_name,...
            mean(fmin_MT_BO_K_D(end,:)),s(problem,1),mean(fmin_MT_BO(end,:)),...
            mean(fmin_MT_BO_K_4D(end,:)),s(problem,2),'\\');
        problem = problem+1;
    end
end
fprintf('  +/=/-   %d/%d/%d    %d/%d/%d\n',...
    sum(strcmp(s(:,1),'$+$')),sum(strcmp(s(:,1),'$=$')),sum(strcmp(s(:,1),'$-$')),...
    sum(strcmp(s(:,2),'$+$')),sum(strcmp(s(:,2),'$=$')),sum(strcmp(s(:,2),'$-$')))

function s = significant_test(result1,result2)
p = signrank(result1,result2);
if p >= 0.05
    s = '$=$';
elseif mean(result1(end,:))< mean(result2(end,:))
    s = '$+$';
else
    s = '$-$';
end
end
