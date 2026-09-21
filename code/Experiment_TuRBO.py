## Simple example of TuRBO-1
from turbo import Turbo1
import numpy as np
from scipy.io import savemat,loadmat
from test_problems import get_problems


num_run = 10
for batch_size in [5,10,20]:
    for num_vari in [30,50,100]:
        # 'Ackley','DixonPrice','Griewank','Levy','Michalewicz','Rastrigin','Rosenbrock','StyblinskiTang','SumSquares','Schwefel'
        for fun_name in ['Ackley','DixonPrice','Griewank','Levy','Michalewicz','Rastrigin','Rosenbrock','StyblinskiTang','SumSquares','Schwefel']:
            obj_fun = get_problems(fun_name,num_vari)
            max_evaluation = 10*num_vari
            load_data = loadmat(f'initial_data/initial_{fun_name}_{num_vari}D.mat')
            initial_x = load_data['initial_x']
            for run in range(num_run):
                fmin_record = np.zeros((max_evaluation-2*num_vari)//batch_size+1)
                turbo_m = Turbo1(
                    f = obj_fun,  # Handle to objective function\n",
                    lb= obj_fun.bounds[0,:].numpy(),  # Numpy array specifying lower bounds\n",
                    ub= obj_fun.bounds[1,:].numpy(),  # Numpy array specifying upper bounds\n",
                    init_data = initial_x[:,:,run],  # Number of initial bounds from an Symmetric Latin hypercube design\n",
                    max_evals = max_evaluation,  # Maximum number of evaluations\n",
                    batch_size = batch_size,  # How large batch size TuRBO uses\n",
                    verbose = False,  # Print information from each batch\n",
                    use_ard = True,  # Set to true if you want to use ARD for the GP kernel\n",
                    max_cholesky_size = 2000,  # When we switch from Cholesky to Lanczos\n",
                    n_training_steps = 50,  # Number of steps of ADAM to learn the hypers\n",
                    min_cuda = 1024,  # Run on the CPU for small datasets\n",
                    device = "cpu",  # \"cpu\" or \"cuda\"\n",
                    dtype ="float64",  # float64 or float32\n",
                    subspace = False
                    )
                turbo_m.optimize()

                X = turbo_m.X
                fX = turbo_m.fX
                for ii in range((max_evaluation-2*num_vari)//batch_size+1):
                    fmin_record[ii] = min(fX[0:2*num_vari+batch_size*ii,0])
                print(f'TuRBO-1 on {num_vari}-D {fun_name}, run: {run}, batch size: {batch_size}')
                savemat(f'result_TuRBO/TuRBO_{fun_name}_{num_vari}D_q{batch_size}_run{run}.mat', {'fmin_record':fmin_record})
