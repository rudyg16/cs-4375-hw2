Instructions for running

If you want to run and reproduce the results create a venv with:

    python3 -m venv venv //Will make the venv
    pip install requirements.txt //install all the requirements
    python3 NeuralNet.py //Run file, random seed is same so it will always produce same thing


CHANGES

Constructor: 
    I needed a way to make the results persistent, so I added another attribute to the class.

Preprocess:
    I identified one of the columns as the target and separated it & converted non number column types such as dates to numbers in the form of seconds.
    
    I imputed values that were missing with the mean & created a correlation matrix to crossreference the relevant features to the target & pruned a few with a low correlation(<.05).

Model:
    I completed the training and evaluation by creating multiple neural network configurations using MLPRegressor from scikit learn.
    Each model varies in activation function (sigmoid, tanh, relu), learning rate (0.01, 0.1), number of iterations (100, 200), and hidden layers (2, 3).

    For each combination, the model is trained, evaluated, and its results — including training loss, test R^2, and mean squared error are stored in the class’s results attribute.
    I also plotted each model’s loss curve across epochs on a shared plot to visualize performance differences and saved it as an image.

    Finally, I exported all model results to a CSV and formatted image table, and printed a summary of the best performing model based on the highest R^2 score.