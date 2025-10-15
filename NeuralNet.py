#####################################################################################################################
#   Assignment 2: Neural Network Analysis
#   This is a starter code in Python 3.6 for a neural network.
#   You need to have numpy and pandas installed before running this code.
#   You need to complete all TODO marked sections
#   You are free to modify this code in any way you want, but need to mention it
#       in the README file.
#
#####################################################################################################################


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo 
from sklearn.model_selection import train_test_split
from sklearn import preprocessing 
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error



import itertools

class NeuralNet:
    def __init__(self, dataset_id=360):
        self.dataset_id = dataset_id
        self.processed_X = None
        self.processed_y = None
        self.low_corr_features = None
        self.results = []




    # TODO: Write code for pre-processing the dataset, which would include
    # standardization, normalization,
    #   categorical to numerical, etc
    
    def preprocess(self, threshold=0.05):
        air_quality = fetch_ucirepo(id=self.dataset_id) 
        
        X = air_quality.data.features
        y = X['CO(GT)']
        X = X.drop(columns=['CO(GT)'])#separate the target 

        X = X.replace(to_replace=-200, value=np.nan)#remove nulls

        X['Time'] = pd.to_timedelta(X['Time'])
        X['Time'] = X['Time'].dt.total_seconds() 
        X['Date'] = pd.to_datetime(X['Date'], format='%m/%d/%Y', errors='coerce') 
        X['Date'] = (X['Date'].astype('int64') / 1_000_000_000)#convert to normal seconds
        
        imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
        X.iloc[:, :] = imputer.fit_transform(X) 

        scaler = preprocessing.StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

        df_full_scaled = X_scaled_df.copy() 
        df_full_scaled['CO(GT)'] = y.values

        full_corr_matrix = df_full_scaled.corr()

        target_corr = full_corr_matrix['CO(GT)'].abs().sort_values(ascending=False)
        target_corr = target_corr.drop('CO(GT)')

        self.low_corr_features = target_corr[target_corr < threshold].index.tolist()

        X_pruned = X_scaled_df.drop(columns=self.low_corr_features)

        self.processed_X = X_pruned
        self.processed_y = y
        
        return self.processed_X, self.processed_y

    # TODO: Train and evaluate models for all combinations of parameters
    # specified in the init method. We would like to obtain following outputs:
    #   1. Training Accuracy and Error (Loss) for every model
    #   2. Test Accuracy and Error (Loss) for every model
    #   3. History Curve (Plot of Accuracy against training steps) for all
    #       the models in a single plot. The plot should be color coded i.e.
    #       different color for each model

    def train_evaluate(self):
        ncols = len(self.processed_X.columns)
        nrows = len(self.processed_X.index)
        X = self.processed_X.iloc[:, 0:(ncols - 1)]
        y = self.processed_X.iloc[:, (ncols-1)]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y)

        # Below are the hyperparameters that you need to use for model evaluation
        # You can assume any fixed number of neurons for each hidden layer. 
        
        activations = ['logistic', 'tanh', 'relu']
        learning_rate = [0.01, 0.1]
        max_iterations = [100, 200] # also known as epochs
        num_hidden_layers = [2, 3]
        num_neurons = 40


        # Create the neural network and be sure to keep track of the performance
        #   metrics

        # Plot the model history for each model in a single plot
        # model history is a plot of accuracy vs number of epochs
        # you may want to create a large sized plot to show multiple lines
        # in a same figure.

        if self.processed_X is None or self.processed_y is None:
            print("Error: Data not preprocessed. Running preprocess().")
            self.preprocess()

        X = self.processed_X.values
        y = self.processed_y
        X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
        
        param_combinations = list(itertools.product(activations, learning_rate, max_iterations, num_hidden_layers))
        
        plt.figure(figsize=(18, 10))
        plt.title('Training Loss Curve (Loss vs. Epochs) for All MLP Models')
        plt.xlabel('Epochs')
        plt.ylabel('Loss (Mean Squared Error)')
        plt.grid(True, linestyle='--', alpha=0.6)

        print("--- Neural Network Training Results ---")
        print("{:<10} | {:<10} | {:<10} | {:<10} | {:<15} | {:<15} | {:<15}".format(
            "Activation", "LR", "Max Iter", "Layers", "Train Loss", "Test R2", "Test MSE"))
        print("-" * 85)

        for activation, lr, max_iter, n_layers in param_combinations:
            # Determine hidden layer structure
            hidden_layer_sizes = tuple([num_neurons] * n_layers)
            
            # model configuration name for reporting and plotting
            model_name = (
                f"Act={activation}, LR={lr}, Iter={max_iter}, Layers={n_layers}x{num_neurons}"
            )

            
            try:
                mlp = MLPRegressor(
                    hidden_layer_sizes=hidden_layer_sizes,
                    activation=activation,
                    solver='adam',  
                    alpha=0.0001,  # regularization to prevent overfitting
                    batch_size='auto',
                    learning_rate_init=lr,
                    max_iter=max_iter,
                    shuffle=True,
                    random_state=42, # keep state seed same so it produces same
                    verbose=False,
                    early_stopping=True, 
                    n_iter_no_change=20 # stop if loss doesn't improve for 20 epochs
                )
                
                # Train the model
                mlp.fit(X_train, y_train)
                train_loss = mlp.loss_
                y_pred = mlp.predict(X_test)

                test_r2 = r2_score(y_test, y_pred)#get r^2
                test_mse = mean_squared_error(y_test, y_pred)#get mse

                self.results.append({
                    'name': model_name,
                    'activation': activation,
                    'learning_rate': lr,
                    'max_iter': max_iter,
                    'layers': n_layers,
                    'train_loss': train_loss,
                    'test_r2': test_r2,
                    'test_mse': test_mse,
                    'loss_curve': mlp.loss_curve_
                })

                #print in console
                print("{:<10} | {:<10} | {:<10} | {:<10} | {:<15.4f} | {:<15.4f} | {:<15.4f}".format(
                    activation, lr, max_iter, n_layers, train_loss, test_r2, test_mse))
                
                # 3. History Curve (Plot of Accuracy against training steps) for all
                #    the models in a single plot. The plot should be color coded i.e.
                #    different color for each model
                plt.plot(mlp.loss_curve_, label=model_name)
                
            except Exception as e:
                print(f"Model failed for {model_name}: {e}")
                
        # finalize the plot
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        output_path = "neural_network_loss_curves.png"
        plt.savefig(output_path, dpi=300)
        print(f"Saved training loss plot to '{output_path}'")
        results_df = pd.DataFrame(self.results)
        fig, ax = plt.subplots(figsize=(10, len(results_df) * 0.4 + 1))
        ax.axis('off')
        table = ax.table(
            cellText=results_df[['activation','learning_rate','max_iter','layers','train_loss','test_r2','test_mse']].round(4).values,
            colLabels=['Activation','LR','Max Iter','Layers','Train Loss','Test R2','Test MSE'],
            loc='center'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.4)
        plt.tight_layout()
        plt.savefig("neural_network_results_table.png", dpi=300)
        print("Saved results table to 'neural_network_results_table.png'")
        
        
        return self.results

        




if __name__ == "__main__":
    # Initialize the class
    neural_network = NeuralNet()
    
    # Run preprocessing
    X, y = neural_network.preprocess()
    print(f"Preprocessing complete — shape: {X.shape}, Target length: {len(y)}")

    # Train and evaluate all models
    results = neural_network.train_evaluate()

    # Convert results list of dicts to a DataFrame
    results_df = pd.DataFrame(results)

    # Save results to a CSV file
    results_df.to_csv("neural_network_results.csv", index=False)
    print("\n Results saved to 'neural_network_results.csv'")

    
