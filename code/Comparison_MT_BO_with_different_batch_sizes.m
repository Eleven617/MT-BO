clearvars;close all;clc;
addpath('result_EI','result_MT_BO','test_problems')
for num_vari = [30,50,100]
	for name =  {'DixonPrice','Griewank','Rastrigin','Rosenbrock'}
        fun_name = char(name);
        max_evaluation = 10*num_vari;
        [lower_bound,upper_bound,f_min] = Test_Function(fun_name,num_vari);
        fun_name = char(name);
        load(strcat('EI_',fun_name,'_',num2str(num_vari),'D.mat'));
        fmin_q1 = (fmin_record - f_min);
        load(strcat('MT_BO_',fun_name,'_',num2str(num_vari),'D_q5.mat'));
        fmin_q5 = (fmin_record - f_min);
        load(strcat('MT_BO_',fun_name,'_',num2str(num_vari),'D_q10.mat'));
        fmin_q10 = (fmin_record - f_min);
        load(strcat('MT_BO_',fun_name,'_',num2str(num_vari),'D_q20.mat'));
        fmin_q20 = (fmin_record - f_min);

        median_q1 = prctile(fmin_q1,50,2);
        median_q5 = prctile(fmin_q5,50,2);
        median_q10 = prctile(fmin_q10,50,2);
        median_q20 = prctile(fmin_q20,50,2);
        lower_bound_q1 = prctile(fmin_q1,25,2);
        lower_bound_q5 = prctile(fmin_q5,25,2);
        lower_bound_q10 = prctile(fmin_q10,25,2);
        lower_bound_q20 = prctile(fmin_q20,25,2);
        upper_bound_q1 = prctile(fmin_q1,75,2);
        upper_bound_q5 = prctile(fmin_q5,75,2);
        upper_bound_q10 = prctile(fmin_q10,75,2);
        upper_bound_q20 = prctile(fmin_q20,75,2);
        figure;
        plot(0:size(median_q1,1)-1,median_q1); hold on;
        plot(0:size(median_q5,1)-1,median_q5);
        plot(0:size(median_q10,1)-1,median_q10);
        plot(0:size(median_q20,1)-1,median_q20,'k');
        h = fill([(0:size(median_q1,1)-1)';(size(median_q1,1)-1:-1:0)'],[lower_bound_q1;upper_bound_q1(end:-1:1)],[0 0.4470 0.7410]);set(h,'edgealpha',0,'facealpha',0.2);
        h = fill([(0:size(median_q5,1)-1)';(size(median_q5,1)-1:-1:0)'],[lower_bound_q5;upper_bound_q5(end:-1:1)],[0.4660 0.6740 0.1880]);set(h,'edgealpha',0,'facealpha',0.2);
        h = fill([(0:size(median_q10,1)-1)';(size(median_q10,1)-1:-1:0)'],[lower_bound_q10;upper_bound_q10(end:-1:1)],[0.3010 0.7450 0.9330]);set(h,'edgealpha',0,'facealpha',0.2);
        h = fill([(0:size(median_q20,1)-1)';(size(median_q20,1)-1:-1:0)'],[lower_bound_q20;upper_bound_q20(end:-1:1)],[0.6350 0.0780 0.1840]);set(h,'edgealpha',0,'facealpha',0.2);
        title(sprintf('%d-D %s',num_vari,fun_name));
		legend('BO','MT-BO q=5','MT-BO q=10','MT-BO q=20');
		xlabel('number of iterations');
        xlim([0,(max_evaluation-2*num_vari)/5]);
        writematrix([(0:size(median_q1,1)-1)',(2*num_vari:1:max_evaluation)',median_q1],strcat('..\Latex\figures\Comparison_Batchsizes_Evaluations_',fun_name,'_',num2str(num_vari),'D_q1.dat'),'delimiter','\t');
        writematrix([(0:size(median_q5,1)-1)',(2*num_vari:5:max_evaluation)',median_q5],strcat('..\Latex\figures\Comparison_Batchsizes_Evaluations_',fun_name,'_',num2str(num_vari),'D_q5.dat'),'delimiter','\t');
        writematrix([(0:size(median_q10,1)-1)',(2*num_vari:10:max_evaluation)',median_q10],strcat('..\Latex\figures\Comparison_Batchsizes_Evaluations_',fun_name,'_',num2str(num_vari),'D_q10.dat'),'delimiter','\t');
        writematrix([(0:size(median_q20,1)-1)',(2*num_vari:20:max_evaluation)',median_q20],strcat('..\Latex\figures\Comparison_Batchsizes_Evaluations_',fun_name,'_',num2str(num_vari),'D_q20.dat'),'delimiter','\t');
        writematrix([[(0:1:size(median_q1,1)-1)';(size(median_q1,1)-1:-1:0)'],[(0:size(median_q1,1)-1)';(size(median_q1,1)-1:-1:0)'],[lower_bound_q1;upper_bound_q1(end:-1:1)]],strcat('..\Latex\figures\Comparison_Batchsizes_Evaluations_',fun_name,'_',num2str(num_vari),'D_q1_fill.dat'),'delimiter','\t');
        writematrix([[(0:1:size(median_q5,1)-1)';(size(median_q5,1)-1:-1:0)'],[(0:size(median_q5,1)-1)';(size(median_q5,1)-1:-1:0)'],[lower_bound_q5;upper_bound_q5(end:-1:1)]],strcat('..\Latex\figures\Comparison_Batchsizes_Evaluations_',fun_name,'_',num2str(num_vari),'D_q5_fill.dat'),'delimiter','\t');
        writematrix([[(0:1:size(median_q10,1)-1)';(size(median_q10,1)-1:-1:0)'],[(0:size(median_q10,1)-1)';(size(median_q10,1)-1:-1:0)'],[lower_bound_q10;upper_bound_q10(end:-1:1)]],strcat('..\Latex\figures\Comparison_Batchsizes_Evaluations_',fun_name,'_',num2str(num_vari),'D_q10_fill.dat'),'delimiter','\t');
        writematrix([[(0:1:size(median_q20,1)-1)';(size(median_q20,1)-1:-1:0)'],[(0:size(median_q20,1)-1)';(size(median_q20,1)-1:-1:0)'],[lower_bound_q20;upper_bound_q20(end:-1:1)]],strcat('..\Latex\figures\Comparison_Batchsizes_Evaluations_',fun_name,'_',num2str(num_vari),'D_q20_fill.dat'),'delimiter','\t');

        fprintf('%d & %s & %0.6E & %0.6E & %0.6E & %0.6E %s\n',num_vari,fun_name,mean(fmin_q1(end,:)),mean(fmin_q5(end,:)),...
            mean(fmin_q10(end,:)),mean(fmin_q20(end,:)),'\\');

    end



end
