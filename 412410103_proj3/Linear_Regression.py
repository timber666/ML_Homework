import numpy as np
import argparse
import os
from DataLoader import DataLoader
import matplotlib.pyplot as plt


def Linear_Regression(DataLoader: DataLoader):
    """
    Do the Linear_Regression here on your own.
    weights -> 2 * 1 resulted weight matrix  
    Ein -> The in-sample error
    """
    weights = np.zeros(2)
    Ein = 0
    ############ START ##########
    # python Linear_Regression.py --path data_1.txt
    # using normal equation
    size = len(DataLoader.data)
    data = np.array(DataLoader.data)
    X = data[:, 0].reshape(-1, 1) # (N, 1) => (N, 2)
    Y = data[:, 1].reshape(-1, 1)
    
    X = np.hstack((X, np.ones((X.shape[0], 1))))  # add W0
    
    weights = np.linalg.inv(X.T @ X) @ X.T @ Y
    
    # in-sample error Ein
    Y_pred = X @ weights # the prediction
    Ein = np.mean((Y - Y_pred)**2)
    
    # the gradient Ein
    gradient = 2/size*(X.T @ X @ weights - X.T @ Y)
    
    print(f"in-sample error Ein: {Ein}")
    print(f"Gradient Ein: {gradient}")
    
    ############ END ############
    return weights, Ein


def main(args):
    try:
        if args.path == None or not os.path.exists(args.path):
            raise
    except:
        print("File not found, please try again")
        exit()

    Loader = DataLoader(args.path)
    weights, Ein = Linear_Regression(DataLoader=Loader)

    # This part is for plotting the graph
    plt.title(
        'Linear Regression, Ein = %.2f' % (Ein))
    plt.xlim(-100, 100)
    plt.ylim(-100, 100)
    Data = np.array(Loader.data)
    plt.scatter(Data[:, 0], Data[:, 1], c='b', label='data')

    x = np.linspace(-100, 100, 10)
    # This is your regression line
    y = weights[0]*x + weights[1]
    plt.plot(x, y, 'g', label='regression line', linewidth='1')
    plt.legend()
    plt.show()


if __name__ == '__main__':

    parse = argparse.ArgumentParser(
        description='Place the .txt file as your path input')
    parse.add_argument('--path', type=str, help='Your file path')
    args = parse.parse_args()
    main(args)
