clearvars;clc;close all;
addpath('GP_model','test_problems','initial_data');
num_run = 10;
for batch_size = [5,10,20]
    for num_vari = [30,50,100]
        num_initial = 2*num_vari;
        max_evaluation = 10*num_vari;
        max_iteration = round((max_evaluation-num_initial)/batch_size);
        for problem = {'DixonPrice','Levy','Michalewicz','StyblinskiTang','Schwefel'}
            fun_name = char(problem);
            load(strcat('initial_',fun_name,'_',num2str(num_vari),'D.mat'));
            [lower_bound,upper_bound] = Test_Function(fun_name,num_vari);
            for run = 1:num_run
                sample_x = initial_x(:,:,run);
                sample_y = feval(fun_name,sample_x);
                evaluation = size(sample_x,1);
                iteration = 1;
                [fmin,ind] = min(sample_y);
                best_x = sample_x(ind,:);
                fmin_record = zeros(max_iteration+1,1);
                fmin_record(iteration,1) = fmin;
                best_theta = ones(1,num_vari);
                fprintf('CoEGO on %d-D %s, run: %d, batch size: %d, iteration: %d, evaluation: %d, best: %0.4g\n',num_vari,fun_name,run,batch_size,iteration-1,evaluation,fmin);
                while iteration <= max_iteration
                    rand_ind = randperm(num_vari);
                    sizes = floor(num_vari/batch_size)*ones(1,batch_size);
                    sizes(1:mod(num_vari,batch_size)) = sizes(1:mod(num_vari,batch_size))+1;
                    sub_indices = mat2cell(rand_ind,1,sizes);
                    infill_x = zeros(batch_size,num_vari);
                    theta_batch = cell(batch_size,1);
                    for ii = 1:batch_size
                        index = sub_indices{ii};
                        sub_vari = length(index);
                        kriging_model = GP_Train_Cooperative(sample_x,sample_y,lower_bound,upper_bound,best_theta,0.001*ones(1,sub_vari),1000*ones(1,sub_vari),index);
                        theta_batch{ii} = kriging_model.theta(index);
                        optimal_x = Optimizer_GA(@(x)-Infill_ESSI(x,kriging_model,fmin,best_x,index),sub_vari,lower_bound(index),upper_bound(index),10*sub_vari,200);
                        infill_x(ii,:) = best_x;
                        infill_x(ii,index) = optimal_x;
                    end
                    infill_y = feval(fun_name,infill_x);
                    sample_x = [sample_x;infill_x];
                    sample_y = [sample_y;infill_y];
                    for ii = 1:batch_size
                        best_theta(sub_indices{ii}) = theta_batch{ii};
                    end
                    iteration = iteration+1;
                    evaluation = evaluation+size(infill_x,1);
                    [fmin,ind] = min(sample_y);
                    best_x = sample_x(ind,:);
                    fmin_record(iteration,1) = fmin;
                    fprintf('CoEGO on %d-D %s, run: %d, batch size: %d, iteration: %d, evaluation: %d, best: %0.4g\n',num_vari,fun_name,run,batch_size,iteration-1,evaluation,fmin)
                end
                save(strcat('result_COEGO\CoEGO_',fun_name,'_',num2str(num_vari),'D_q',num2str(batch_size),'_run',num2str(run),'.mat'),'fmin_record');
            end
        end
    end
end
