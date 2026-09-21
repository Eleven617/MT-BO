from scipy.stats import qmc
import torch
import numpy as np
from test_problems import get_problems
from scipy.io import savemat
num_run = 10
for fun_name in ['Ackley','DixonPrice','Griewank','Levy','Michalewicz',
    'Rastrigin','Rosenbrock','StyblinskiTang','SumSquares','Schwefel']:
    for num_vari in [10,20]:
        num_initial = 2*num_vari
        obj_fun = get_problems(fun_name,num_vari)
        bounds = obj_fun.bounds
        sampler = qmc.LatinHypercube(d=num_vari)
        initial_x = np.zeros((num_initial,num_vari,num_run))
        for i in range(num_run):
            initial_x[:,:,i] = torch.from_numpy(sampler.random(n=num_initial))*(bounds[1,:]-bounds[0,:]) + bounds[0,:]
            print(f'{num_vari}-D {fun_name}, run: {i}')
        savemat(f'initial_data\\initial_{fun_name}_{num_vari}D.mat', {'initial_x':initial_x})
