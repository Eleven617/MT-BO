clearvars;close all;clc;
kb_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(kb_dir,'result_EI'),fullfile(kb_dir,'result_MT_BO'),fullfile(kb_dir,'test_problems'));

num_vari_list = [30,50,100];
problem_names = {'Ackley','DixonPrice','Griewank','Levy','Michalewicz','Rastrigin','Rosenbrock','StyblinskiTang','SumSquares','Schwefel'};
batch_sizes = [1,5,10,20];
algorithm_names = {'EI','MT-BO q=5','MT-BO q=10','MT-BO q=20'};
num_problems = length(num_vari_list)*length(problem_names);

dimensions = zeros(num_problems,1);
function_names = strings(num_problems,1);
final_simple_regret = zeros(num_problems,length(batch_sizes),10);
mean_final_regret = zeros(num_problems,length(batch_sizes));
best_index = zeros(num_problems,1);

comparison_data_dir = fullfile(kb_dir,'comparison_data');
if ~exist(comparison_data_dir,'dir')
    mkdir(comparison_data_dir);
end
table_tex_file = fullfile(kb_dir,'..','latex','Comparison_EI_MT_BO_Batchsizes.tex');
fid = fopen(table_tex_file,'w');
assert(fid ~= -1,'Cannot open the LaTex table file for writing.');

fprintf(fid,'%s\n','\begin{table*}');
fprintf(fid,'%s\n','\caption{Simple regrets obtained by the EI and the proposed MT-BO with different batch sizes. The mean results of ten independent runs are reported, and the best result in each row is highlighted in bold.}');
fprintf(fid,'%s\n','\label{table_MT_BO_batchsizes}');
fprintf(fid,'%s\n','\centering');
fprintf(fid,'%s\n','\renewcommand{\arraystretch}{1.1}');
fprintf(fid,'%s\n','\resizebox{0.8\textwidth}{!}{');
fprintf(fid,'%s\n','\begin{tabular}{c c c c c c}');
fprintf(fid,'%s\n','\toprule');
fprintf(fid,'%s\n','$d$ & $f$ & EI ($q=1$) & MT-BO ($q=5$) & MT-BO ($q=10$) & MT-BO ($q=20$) \\');
fprintf(fid,'%s\n','\midrule');

problem = 1;
for num_vari = num_vari_list
    for name = problem_names
        fun_name = char(name);
        [~,~,f_min] = Test_Function(fun_name,num_vari);

        result = load(fullfile(kb_dir,'result_EI',strcat('EI_',fun_name,'_',num2str(num_vari),'D.mat')));
        fmin_q1 = max(result.fmin_record-f_min,eps);
        result = load(fullfile(kb_dir,'result_MT_BO',strcat('MT_BO_',fun_name,'_',num2str(num_vari),'D_q5.mat')));
        fmin_q5 = max(result.fmin_record-f_min,eps);
        result = load(fullfile(kb_dir,'result_MT_BO',strcat('MT_BO_',fun_name,'_',num2str(num_vari),'D_q10.mat')));
        fmin_q10 = max(result.fmin_record-f_min,eps);
        result = load(fullfile(kb_dir,'result_MT_BO',strcat('MT_BO_',fun_name,'_',num2str(num_vari),'D_q20.mat')));
        fmin_q20 = max(result.fmin_record-f_min,eps);

        final_simple_regret(problem,1,:) = fmin_q1(end,:);
        final_simple_regret(problem,2,:) = fmin_q5(end,:);
        final_simple_regret(problem,3,:) = fmin_q10(end,:);
        final_simple_regret(problem,4,:) = fmin_q20(end,:);
        mean_final_regret(problem,:) = mean(squeeze(final_simple_regret(problem,:,:)),2)';
        [~,best_index(problem)] = min(mean_final_regret(problem,:));
        dimensions(problem) = num_vari;
        function_names(problem) = string(fun_name);

        table_values = strings(1,length(batch_sizes));
        for ii = 1:length(batch_sizes)
            if ii == best_index(problem)
                table_values(ii) = sprintf('%s{%0.2E}','\textbf',mean_final_regret(problem,ii));
            else
                table_values(ii) = sprintf('%0.2E',mean_final_regret(problem,ii));
            end
        end
        fprintf(fid,'%d & %s & %s & %s & %s & %s %s\n',num_vari,fun_name,table_values(1),table_values(2),table_values(3),table_values(4),'\\');
        fprintf('%d & %s & %s & %s & %s & %s %s\n',num_vari,fun_name,table_values(1),table_values(2),table_values(3),table_values(4),'\\');
        problem = problem+1;
    end
end

fprintf(fid,'%s\n','\bottomrule');
fprintf(fid,'%s\n','\end{tabular}');
fprintf(fid,'%s\n','}');
fprintf(fid,'%s\n','\end{table*}');
fclose(fid);

save(fullfile(comparison_data_dir,'Comparison_EI_MT_BO_Batchsizes.mat'),...
    'dimensions','function_names','batch_sizes','algorithm_names','final_simple_regret','mean_final_regret','best_index');

table_data = table(dimensions,function_names,mean_final_regret(:,1),mean_final_regret(:,2),...
    mean_final_regret(:,3),mean_final_regret(:,4),best_index,...
    'VariableNames',{'dimension','function_name','EI_q1','MT_BO_q5','MT_BO_q10','MT_BO_q20','best_index'});
writetable(table_data,fullfile(comparison_data_dir,'Comparison_EI_MT_BO_Batchsizes.dat'),...
    'FileType','text','Delimiter','\t');
