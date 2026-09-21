import torch
import numpy as np
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize,Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import qExpectedImprovement
from botorch.optim import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.kernels.matern_kernel import MaternKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy.io import savemat,loadmat
from test_problems import get_problems
import warnings
warnings.filterwarnings("ignore")


num_run = 10
for batch_size in [5,10,20]:
    for num_vari in [30, 50,100]:
        # 'Ackley','DixonPrice','Griewank','Levy','Michalewicz','Rastrigin','Rosenbrock','StyblinskiTang','SumSquares','Schwefel'
        for fun_name in ['Ackley','DixonPrice','Griewank','Levy','Michalewicz','Rastrigin','Rosenbrock','StyblinskiTang','SumSquares','Schwefel']:
            num_initial = 2*num_vari
            max_evaluation = 10*num_vari
            obj_fun = get_problems(fun_name,num_vari)
            bounds = obj_fun.bounds
            load_data = loadmat(f'initial_data/initial_{fun_name}_{num_vari}D.mat')
            initial_x = load_data['initial_x']
            initial_x = torch.from_numpy(initial_x)
            for run in range(num_run):
                fmin_record = np.zeros((max_evaluation-num_initial)//batch_size+1)
                train_x = initial_x[:,:,run]
                train_y = obj_fun(train_x).unsqueeze(-1)
                fmin = train_y.max()
                iteration = 0
                fmin_record[iteration] = -fmin
                evaluation = train_x.shape[0]
                print(f'qEI on {num_vari}-D {fun_name}, run: {run}, batch size: {batch_size}, iterations: {iteration}, evaluations: {evaluation}, fmin: {-fmin:0.2f}')
                while evaluation < max_evaluation:
                    model = SingleTaskGP(train_X=train_x,
                                        train_Y=train_y,
                                        covar_module=MaternKernel(nu=2.5),
                                        input_transform=Normalize(d=num_vari),
                                        outcome_transform=Standardize(m=1)
                                        )
                    mll = ExactMarginalLogLikelihood(model.likelihood, model)
                    fit_gpytorch_mll(mll)
                    acq_fun = qExpectedImprovement(model=model,best_f=fmin,sampler=SobolQMCNormalSampler(torch.Size([1024])))
                    new_x,acq_EI = optimize_acqf(acq_function=acq_fun,
                                            bounds = bounds,
                                            q = batch_size,
                                            num_restarts=20,
                                            raw_samples=1024
                                            )
                    new_y   = obj_fun(new_x).unsqueeze(-1)
                    train_x = torch.cat([train_x,new_x])
                    train_y = torch.cat([train_y,new_y])
                    fmin = train_y.max()
                    evaluation = train_x.shape[0]
                    iteration = iteration + 1
                    fmin_record[iteration] = -fmin
                    print(f'qEI on {num_vari}-D {fun_name}, run: {run}, batch size: {batch_size}, iterations: {iteration}, evaluations: {evaluation}, fmin: {-fmin:0.2f}')

                savemat(f'result_qEI/qEI_{fun_name}_{num_vari}D_q{batch_size}_run{run}.mat', {'fmin_record':fmin_record})
