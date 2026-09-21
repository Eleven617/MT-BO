clearvars;clc;close all;

num_run = 10;
algorithm = {'MT_BO','qEI','qLogEI','TuRBO','CoEGO','KB','CLmin'};
result_dir = {'result_MT_BO','result_qEI','result_qlogEI','result_TuRBO','result_COEGO','result_KB','result_CL'};
run_start = [0,0,0,0,1,1,1];

for batch_size = [5,10,20]
    for num_vari = [30,50,100]
        max_evaluation = 10*num_vari;
        num_initial = 2*num_vari;
        max_iteration = (max_evaluation-num_initial)/batch_size;
        for problem = {'DixonPrice','Levy','Michalewicz','StyblinskiTang','Schwefel'}
            fun_name = char(problem);
            for ii = 1:length(algorithm)
                fmin_record = zeros(max_iteration+1,num_run);
                for run = 1:num_run
                    run_number = run+run_start(ii)-1;
                    result = load(strcat(result_dir{ii},'\',algorithm{ii},'_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'_run',num2str(run_number),'.mat'));
                    fmin_record(:,run) = result.fmin_record(:);
                end
                save(strcat(result_dir{ii},'\',algorithm{ii},'_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'.mat'),'fmin_record');
            end
        end
    end
end
