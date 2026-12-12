# -*- coding: utf-8 -*-
"""
Created on Wed Feb 26 09:42:01 2025
In this file we build the neural network presented at pag. 5 in the presentation's slide
It is composed by 
1) a fully connected layer with two layer
2) a DNN with feedback
"""

import math
import torch
import torch.nn as nn

# c_t is mapped log-uniformly into [C_MIN, C_MAX] and starts at C0 (~EKF, since REKF -> EKF as c -> 0).
LOG_C_MIN, LOG_C_MAX, LOG_C0 = math.log(1e-8), math.log(10.0), math.log(1e-5)


class RT_KalmanNet_GRU_nn(nn.Module):
    def __init__(self, input_size_fcl,output_size_fcl, hidden_sizes, output_size_DNN):
        """
        Args:
            input_size (int): Number of input neurons of the Fully Connected Layer.
            hidden_sizes (list of int): List with the number of neurons of each hidden layer of the DNN.
            output_size (int): Number of output neurons of the DNN.
        """
        super().__init__()

        #Creation of the fully connected layer
        self.fcl = nn.Linear(input_size_fcl, output_size_fcl)

        # 2) Core GRU layer (replaces the DNN with manual feedback)
        # We use hidden_sizes[0] as the dimension of the GRU hidden state
        self.hidden_dim = hidden_sizes[0] if isinstance(hidden_sizes, list) else hidden_sizes
        self.num_layers = 1  # 1 GRU layer as in Figure 3 of the paper
        self.gru = nn.GRU(input_size=output_size_fcl, hidden_size=self.hidden_dim, num_layers=self.num_layers)

        # 3) Fully connected output layer
        self.output_layer = nn.Linear(self.hidden_dim, output_size_DNN)
        self.output_layer.weight.data.mul_(0.01)
        nn.init.constant_(self.output_layer.bias, math.log((LOG_C0 - LOG_C_MIN) / (LOG_C_MAX - LOG_C0)))

        # Initial hidden state h_0 of the GRU: shape (num_layers, batch_size=1, hidden_dim)
        self.hn = torch.zeros(self.num_layers, 1, self.hidden_dim)

    def init_hidden(self):
        """Resets the hidden state h_0 to zero at the start of each new sequence (for BPTT)"""
        self.hn = torch.zeros(self.num_layers, 1, self.hidden_dim)

    def forward(self, x):
        """
        Args:
            x (Tensor): input of the network (expected row vector of dimension input_size_fcl)

        Returns:
            Tensor: Output of DNN.
        """
        # Fully Connected Layer
        x = torch.relu(self.fcl(x))
        
        # Reshape for nn.GRU: (seq_len=1, batch_size=1, input_size=output_size_fcl)
        x_gru_in = x.view(1, 1, -1)

        # 2) Pass through the GRU (keeps the graph connected over time for BPTT!)
        gru_out, self.hn = self.gru(x_gru_in, self.hn)

        # Remove the dimensions (1, 1, hidden_dim) -> (hidden_dim,)
        gru_out = gru_out.view(-1)

        # 3) Fully Connected Output Layer (sigmoid or softplus/exp to guarantee c_t > 0)
        final_output = torch.exp(LOG_C_MIN + torch.sigmoid(self.output_layer(gru_out)) * (LOG_C_MAX - LOG_C_MIN))  # c in [C_MIN, C_MAX]

        return final_output
