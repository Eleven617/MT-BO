function [lower_bound,upper_bound,f_min] = Test_Function(fun_name,num_vari)

switch fun_name
    case 'SumSquares'
        lower_bound = -5.12*ones(1,num_vari);
        upper_bound = 5.12*ones(1,num_vari);
        f_min = 0;
    case 'Rosenbrock'
        lower_bound = -5*ones(1,num_vari);
        upper_bound = 10*ones(1,num_vari);
        f_min = 0;
    case 'DixonPrice'
        lower_bound = -10*ones(1,num_vari);
        upper_bound = 10*ones(1,num_vari);
        f_min = 0;
    case 'Ackley'
        lower_bound = -32.768*ones(1,num_vari);
        upper_bound = 32.768*ones(1,num_vari);
        f_min = 0;
    case 'Rastrigin'
        lower_bound = -5.12*ones(1,num_vari);
        upper_bound = 5.12*ones(1,num_vari);
        f_min = 0;
    case 'Griewank'
        lower_bound = -600*ones(1,num_vari);
        upper_bound = 600*ones(1,num_vari);
        f_min = 0;
    case 'Levy'
        lower_bound = -10*ones(1,num_vari);
        upper_bound = 10*ones(1,num_vari);
        f_min = 0;
    case 'Michalewicz'
        lower_bound = zeros(1,num_vari);
        upper_bound = pi*ones(1,num_vari);
        switch num_vari
            case 2
                f_min = -1.8013034;
            case 4
                f_min = -3.699;
            case 5
                f_min = -4.687658;
            case 8
                f_min = -7.664;
            case 10
                f_min = -9.66015;
            case 20
                f_min = -19.64;
            case 30
                f_min = -29.63;
            case 50
                f_min = -49.40;
            case 100
                f_min = -95.95;
        end
    case 'StyblinskiTang'
        lower_bound = -5*ones(1,num_vari);
        upper_bound = 5*ones(1,num_vari);
        f_min = -39.166166*num_vari;
    case 'Schwefel'
        lower_bound = -500*ones(1,num_vari);
        upper_bound = 500*ones(1,num_vari);
        f_min = 0;
end
