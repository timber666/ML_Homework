import numpy as np
import argparse
from DataLoader import DataLoader
import os
import matplotlib.pyplot as plt
import time


def pocket(DataLoader: DataLoader) -> np.ndarray:
    """
    Do the Pocket algorithm here on your own.
    weight_matrix -> 3 * 1 resulted weight matrix  

    """
    weight_matrix = np.zeros(3)
    s = time.time()
    ############ START ##########
    N = len(DataLoader.label)
    best_weight = np.copy(weight_matrix)
    best_error_count = N
    iteration_count = 0
    for _ in range(1000):
        error_count = 0
        for i in range(N):
            y = DataLoader.label[i]
            x1 = DataLoader.data[i][1]
            x2 = DataLoader.data[i][2]
            X = np.array([1, x1, x2])
            
            # if it has the wrong answer
            if y*np.dot(weight_matrix, X) <= 0:
                weight_matrix += y*X
                iteration_count += 1
                
                # calculate best error
                error_count = sum(y_j * np.dot(weight_matrix, np.array([1, x_j[1], x_j[2]])) <= 0 
                                  for x_j, y_j in zip(DataLoader.data, DataLoader.label))
    
                if error_count < best_error_count:
                    best_weight = np.copy(weight_matrix)
                    best_error_count = error_count
                    
        if best_error_count == 0:
            break
    print("count iteration: ", iteration_count)
    predictions = np.sign(np.dot(DataLoader.data, best_weight))
    correct = np.sum(predictions == DataLoader.label)
    accuracy = correct / len(DataLoader.label)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    ############ END ############
    e = time.time()
    print("ex time = %f" % (e-s))
    return best_weight


def main(args):
    try:
        if args.path == None or not os.path.exists(args.path):
            raise
    except:
        print("File not found, please try again")
        exit()

    Loader = DataLoader(args.path)
    updated_weight = pocket(DataLoader=Loader)

    # This part is for plotting the graph
    plt.xlim(-1000, 1000)
    plt.ylim(-1000, 1000)
    plt.scatter(Loader.cor_x_pos, Loader.cor_y_pos,
                c='b', label='pos data')
    plt.scatter(Loader.cor_x_neg, Loader.cor_y_neg,
                c='r', label='neg data')

    x = np.linspace(-1000, 1000, 100)
    # This is the base line
    y1 = 3*x+5
    # This is your split line
    y2 = (updated_weight[1]*x + updated_weight[0]) / (-updated_weight[2])
    plt.plot(x, y1, 'g', label='base line', linewidth='1')
    plt.plot(x, y2, 'y', label='split line', linewidth='1')
    plt.legend()
    plt.show()


if __name__ == '__main__':

    parse = argparse.ArgumentParser(
        description='Place the .txt file as your path input')
    parse.add_argument('--path', type=str, help='Your file path')
    args = parse.parse_args()
    main(args)
