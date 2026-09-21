clearvars;clc;close all;
addpath('GP_model','test_problems','initial_data');
num_run = 10;
for batch_size = [5,10,20]
    for num_vari = [30,50,100]
        num_initial = 2*num_vari;
        max_evaluation = 10*num_vari;
        additional_evaluation = max_evaluation-num_initial;
        max_iteration = round(additional_evaluation/batch_size);
        for problem = {'DixonPrice','Levy','Michalewicz','StyblinskiTang','Schwefel'}
            fun_name = char(problem);
            load(strcat('initial_',fun_name,'_',num2str(num_vari),'D.mat'));
            [lower_bound,upper_bound] = Test_Function(fun_name,num_vari);
            for run = 1:num_run
                sample_x = initial_x(:,:,run);
                sample_y = feval(fun_name,sample_x);
                evaluation = size(sample_x,1);
                iteration = 1;
                fmin = min(sample_y);
                fmin_record = zeros(max_iteration+1,1);
                fmin_record(iteration,1) = fmin;
                fprintf('CL on %d-D %s, run: %d, batch size: %d, iteration: %d, evaluation: %d, best: %0.4g\n',num_vari,fun_name,run,batch_size,iteration-1,evaluation,fmin);
                while iteration <= max_iteration
                    GP_model = GP_Train(sample_x,sample_y,lower_bound,upper_bound,1,0.001,1000);
                    infill_x = zeros(batch_size,num_vari);
                    virtual_y = zeros(batch_size,1);
                    for ii = 1: batch_size
                        [infill_x(ii,:),max_EI] = Optimizer_GA(@(x)-Infill_EI(x,GP_model,fmin),num_vari,lower_bound,upper_bound,10*num_vari,100);
                        virtual_y(ii) = min(sample_y);
                        GP_model = GP_Train([sample_x;infill_x(1:ii,:)],[sample_y;virtual_y(1:ii)],lower_bound,upper_bound,GP_model.theta);
                    end
                    infill_y = feval(fun_name,infill_x);
                    sample_x = [sample_x;infill_x];
                    sample_y = [sample_y;infill_y];
                    iteration = iteration+1;
                    evaluation = evaluation+size(infill_x,1);
                    fmin = min(sample_y);
                    fmin_record(iteration,1) = fmin;
                    fprintf('CL on %d-D %s, run: %d, batch size: %d, iteration: %d, evaluation: %d, best: %0.4g\n',num_vari,fun_name,run,batch_size,iteration-1,evaluation,fmin)
                end
                save(strcat('result_CL\CL_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'_run',num2str(run),'.mat'),'fmin_record');
            end
        end
    end
end
