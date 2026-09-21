clearvars;close all;clc;
addpath(genpath(cd));
batch_size = 20;
write_data = 1;
num_problems = 30;
s = strings(num_problems,8);
problem = 1;
for num_vari = [30,50,100]
    for name = {'Ackley','DixonPrice','Griewank','Levy','Michalewicz','Rastrigin','Rosenbrock','StyblinskiTang','SumSquares','Schwefel'}
        fun_name = char(name);
        num_initial = 2*num_vari;
        max_evaluation = 10*num_vari;
        [lower_bound,upper_bound,f_min] = Test_Function(fun_name,num_vari);
        load(strcat('result_qEI\qEI_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_qEI = max(fmin_record-f_min,eps);
        load(strcat('result_qlogEI\qLogEI_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_qLogEI = max(fmin_record-f_min,eps);
        load(strcat('result_FqEI\FqEI_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_FqEI = max(fmin_record-f_min,eps);
        load(strcat('result_TuRBO\TuRBO_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_TuRBO = max(fmin_record-f_min,eps);
        load(strcat('result_COEGO\CoEGO_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_CoEGO = max(fmin_record-f_min,eps);
        load(strcat('result_KB\KB_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_KB = max(fmin_record-f_min,eps);
        load(strcat('result_CL\CL_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_CL = max(fmin_record-f_min,eps);
        load(strcat('result_NSMA\NSMA_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_NSMA = max(fmin_record-f_min,eps);
        load(strcat('result_MT_BO\MT_BO_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'));
        fmin_MT_BO = max(fmin_record-f_min,eps);

        s(problem,1) = significant_test(fmin_MT_BO(end,:),fmin_qEI(end,:));
        s(problem,2) = significant_test(fmin_MT_BO(end,:),fmin_qLogEI(end,:));
        s(problem,3) = significant_test(fmin_MT_BO(end,:),fmin_FqEI(end,:));
        s(problem,4) = significant_test(fmin_MT_BO(end,:),fmin_TuRBO(end,:));
        s(problem,5) = significant_test(fmin_MT_BO(end,:),fmin_CoEGO(end,:));
        s(problem,6) = significant_test(fmin_MT_BO(end,:),fmin_KB(end,:));
        s(problem,7) = significant_test(fmin_MT_BO(end,:),fmin_CL(end,:));
        s(problem,8) = significant_test(fmin_MT_BO(end,:),fmin_NSMA(end,:));

        median_qEI = prctile(fmin_qEI,50,2);
        median_qLogEI = prctile(fmin_qLogEI,50,2);
        median_FqEI = prctile(fmin_FqEI,50,2);
        median_TuRBO = prctile(fmin_TuRBO,50,2);
        median_CoEGO = prctile(fmin_CoEGO,50,2);
        median_KB = prctile(fmin_KB,50,2);
        median_CL = prctile(fmin_CL,50,2);
        median_NSMA = prctile(fmin_NSMA,50,2);
        median_MT_BO = prctile(fmin_MT_BO,50,2);

        lower_bound_qEI = prctile(fmin_qEI,25,2);
        lower_bound_qLogEI = prctile(fmin_qLogEI,25,2);
        lower_bound_FqEI = prctile(fmin_FqEI,25,2);
        lower_bound_TuRBO = prctile(fmin_TuRBO,25,2);
        lower_bound_CoEGO = prctile(fmin_CoEGO,25,2);
        lower_bound_KB = prctile(fmin_KB,25,2);
        lower_bound_CL = prctile(fmin_CL,25,2);
        lower_bound_NSMA = prctile(fmin_NSMA,25,2);
        lower_bound_MT_BO = prctile(fmin_MT_BO,25,2);

        upper_bound_qEI = prctile(fmin_qEI,75,2);
        upper_bound_qLogEI = prctile(fmin_qLogEI,75,2);
        upper_bound_FqEI = prctile(fmin_FqEI,75,2);
        upper_bound_TuRBO = prctile(fmin_TuRBO,75,2);
        upper_bound_CoEGO = prctile(fmin_CoEGO,75,2);
        upper_bound_KB = prctile(fmin_KB,75,2);
        upper_bound_CL = prctile(fmin_CL,75,2);
        upper_bound_NSMA = prctile(fmin_NSMA,75,2);
        upper_bound_MT_BO = prctile(fmin_MT_BO,75,2);

        if write_data == 1
            figure;hold on;grid on;
            plot(num_initial:batch_size:max_evaluation,median_qEI);
            plot(num_initial:batch_size:max_evaluation,median_qLogEI);
            plot(num_initial:batch_size:max_evaluation,median_FqEI);
            plot(num_initial:batch_size:max_evaluation,median_TuRBO);
            plot(num_initial:batch_size:max_evaluation,median_CoEGO);
            plot(num_initial:batch_size:max_evaluation,median_KB);
            plot(num_initial:batch_size:max_evaluation,median_CL);
            plot(num_initial:batch_size:max_evaluation,median_NSMA);
            plot(num_initial:batch_size:max_evaluation,median_MT_BO,'k-.');
            title(sprintf('%d-D %s',num_vari,fun_name));
            legend('qEI','qLogEI','FqEI','TuRBO','CoEGO','KB','CL','NSMA','MT-BO')
            writematrix([(num_initial:batch_size:max_evaluation)',median_qEI,median_qLogEI,median_FqEI,median_TuRBO,median_CoEGO,median_KB,median_CL,median_NSMA,median_MT_BO]...
                ,strcat('..\latex\figures\Comparison_Algorithms_',fun_name,'_',num2str(num_vari),'D','_b',num2str(batch_size),'.dat'),'delimiter','\t');
            writematrix([[(num_initial:batch_size:max_evaluation)';(max_evaluation:-batch_size:num_initial)'],...
                [lower_bound_qEI;upper_bound_qEI(end:-1:1)],...
                [lower_bound_qLogEI;upper_bound_qLogEI(end:-1:1)],...
                [lower_bound_FqEI;upper_bound_FqEI(end:-1:1)],...
                [lower_bound_TuRBO;upper_bound_TuRBO(end:-1:1)],...
                [lower_bound_CoEGO;upper_bound_CoEGO(end:-1:1)],...
                [lower_bound_KB;upper_bound_KB(end:-1:1)],...
                [lower_bound_CL;upper_bound_CL(end:-1:1)],...
                [lower_bound_NSMA;upper_bound_NSMA(end:-1:1)],...
                [lower_bound_MT_BO;upper_bound_MT_BO(end:-1:1)]],strcat('..\latex\figures\Comparison_Algorithms_',fun_name,'_',num2str(num_vari),'D','_b',num2str(batch_size),'_fill.dat'),'delimiter','\t')
        end
        fprintf('%d & %s & %0.2E %s & %0.2E %s & %0.2E %s & %0.2E %s & %0.2E %s & %0.2E %s & %0.2E %s & %0.2E %s & %0.2E %s\n',num_vari,fun_name,...
            mean(fmin_qEI(end,:)),s(problem,1),mean(fmin_qLogEI(end,:)),s(problem,2),mean(fmin_FqEI(end,:)),s(problem,3),...
            mean(fmin_TuRBO(end,:)),s(problem,4),mean(fmin_CoEGO(end,:)),s(problem,5),mean(fmin_KB(end,:)),s(problem,6),...
            mean(fmin_CL(end,:)),s(problem,7),mean(fmin_NSMA(end,:)),s(problem,8),mean(fmin_MT_BO(end,:)),'\\');
        problem = problem+1;
    end
end
fprintf('  +/=/-   %d/%d/%d    %d/%d/%d    %d/%d/%d    %d/%d/%d    %d/%d/%d    %d/%d/%d    %d/%d/%d    %d/%d/%d\n',...
    sum(strcmp(s(:,1),'$+$')),sum(strcmp(s(:,1),'$=$')),sum(strcmp(s(:,1),'$-$')),...
    sum(strcmp(s(:,2),'$+$')),sum(strcmp(s(:,2),'$=$')),sum(strcmp(s(:,2),'$-$')),...
    sum(strcmp(s(:,3),'$+$')),sum(strcmp(s(:,3),'$=$')),sum(strcmp(s(:,3),'$-$')),...
    sum(strcmp(s(:,4),'$+$')),sum(strcmp(s(:,4),'$=$')),sum(strcmp(s(:,4),'$-$')),...
    sum(strcmp(s(:,5),'$+$')),sum(strcmp(s(:,5),'$=$')),sum(strcmp(s(:,5),'$-$')),...
    sum(strcmp(s(:,6),'$+$')),sum(strcmp(s(:,6),'$=$')),sum(strcmp(s(:,6),'$-$')),...
    sum(strcmp(s(:,7),'$+$')),sum(strcmp(s(:,7),'$=$')),sum(strcmp(s(:,7),'$-$')),...
    sum(strcmp(s(:,8),'$+$')),sum(strcmp(s(:,8),'$=$')),sum(strcmp(s(:,8),'$-$')))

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
