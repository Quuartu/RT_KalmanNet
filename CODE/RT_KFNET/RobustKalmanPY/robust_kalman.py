#%% Basic libraries for matrix manipulation and math functions

import torch
import time
import torch.nn.functional as func
from KNet.RT_KalmanNet_nn import RT_KalmanNet_nn
from KNet.RT_KalmanNet_GRU_nn import RT_KalmanNet_GRU_nn

#%%
# NOTE! There is a combination of numpy and torch thus if changing something use Tensors!
class RobustKalman():
    def __init__(self, SysModel, test_data, c : float = 1e-3, hard_coded: bool = False,use_nn: bool = False, input_feat_mode: int = 0, hidden_layers: list = [50], sl_model: int = 0, set_noise_matrices: bool = False, Q_mat = torch.eye(3), R_mat = torch.eye(3), use_gru: bool = False, V0 = None, F_jac = None, H_jac = None, predict_first: bool = False):
        
        # Select whether to use the NN or regular REKF model
        self.use_nn = use_nn

        # Select whether to use the original NN or the GRU version
        self.use_gru = use_gru

        self.predict_first = predict_first

        # Import the model from the SysModel class
        self.model = SysModel 
        self.x0 = torch.transpose(SysModel.m1x_0, 0, 1)
        # Setting the noise covariance matrices
        if set_noise_matrices:
            # In case the sys_model matrices are not used
            self.Q = Q_mat
            self.R = R_mat
        else:
            # In case we are using the same noise matrices which generated the data
            self.Q = SysModel.Q
            self.R = SysModel.R
        self.T = SysModel.T 
        self.y = test_data
        self.c = torch.tensor(c)
        self.hard_coded = hard_coded
        self.sl_model = sl_model
        
        # Preallocation of memory for the computation
        self.n = torch.Tensor.numpy(self.Q).shape[0] #state dimension
        self.p = torch.Tensor.numpy(self.R).shape[0] #output dimension

        # Initial error covariance V_0 (default 1e-3*I; Task 3 passes V0 = I as in LFD.m)
        self.V0 = V0 if V0 is not None else 1e-3 * torch.eye(self.n, self.n)
        # Constant Jacobians for linear models (skip autograd); None -> computed as before
        self.F_jac = F_jac
        self.H_jac = H_jac
        
        if self.use_nn:
            self.Xrekf = torch.zeros(self.n, self.T+1, requires_grad=True) 
        else:
            self.Xrekf = torch.zeros(self.n, self.T+1)

        """
        with torch.no_grad():
            self.Xrekf[:,0] = self.x0.squeeze(0)
        """

        if self.use_nn:
            self.input_feat_mode = input_feat_mode
            # Select the input feature set
            if self.input_feat_mode == 0:   # Case {F2}
                input_size_fcl = self.p
            elif self.input_feat_mode == 1 or self.input_feat_mode == 2:    # Case {F1,F2,F4}, {F1,F3,F4}
                input_size_fcl = self.p + self.p + self.n
            elif self.input_feat_mode == 3:     # Case {F1,F2,F3,F4}
                input_size_fcl = self.p + self.p + self.n + self.n
            elif self.input_feat_mode == 4:     # Case {F2,F4}
                input_size_fcl = self.p + self.n
            else:
                raise SystemExit("'input_feat_mode' must be an integer value between 0 and 4")

            # Initialize NN
            if self.use_gru:
                self.nn = RT_KalmanNet_GRU_nn(input_size_fcl, 10, hidden_layers, 1)
            else:
                self.nn = RT_KalmanNet_nn(input_size_fcl, 10, hidden_layers, 1)
        
    # Below one can choose to use either the closed form Jacobian or the numerical one from Pytorch
    def fnComputeJacobianF(self, x_n_temp):
        if self.F_jac is not None:
            return self.F_jac
        if self.hard_coded:
            # torch.diag keeps the autograd graph (torch.tensor([...]) detached it)
            f_jac = torch.diag(self.model.alpha*self.model.beta*torch.cos(self.model.phi + self.model.beta*x_n_temp))
        else:
            f_jac = torch.autograd.functional.jacobian(self.model.f, x_n_temp)
        return f_jac
    
    def fnComputeJacobianH(self, x_rekf_temp):
        if self.H_jac is not None:
            return self.H_jac
        if self.hard_coded:
            h_jac = torch.diag(2*self.model.a*self.model.b*(self.model.c + self.model.b*x_rekf_temp))
        else:
            h_jac = torch.autograd.functional.jacobian(self.model.h,x_rekf_temp)
            
        return h_jac
    
    def fnComputeTheta(self, P_pred):
        # Solves g(theta) = tr((I - theta P)^-1 - I) + log det(I - theta P) - c = 0
        if self.c.item() == 0:
            return torch.tensor(0.0, dtype=P_pred.dtype, device=P_pred.device)

        # float64: in float32 tr(inv(A)-I) and logdet(A) (~1e-5) cancel below c~1e-6 (theta off by up to 86%)
        I_n = torch.eye(self.n, dtype=torch.float64)
        P64 = P_pred.double()
        with torch.no_grad():
            c = self.c.detach().double()
            P = P64.detach()
            t1 = torch.tensor(0.0, dtype=torch.float64)
            t2 = (1-1e-5) / torch.linalg.eigvalsh(0.5*(P + P.T)).max()
            # Bounded loop + tolerance relative to c: the old absolute 1e-5 gave a theta
            # 20-30x too large for c~1e-8 and looped forever for c >~ 20 (float32)
            for _ in range(200):
                theta_val = 0.5*(t1 + t2)
                A = I_n - theta_val*P
                value = torch.trace(torch.linalg.inv(A) - I_n) + torch.linalg.slogdet(A)[1] - c
                if value > 0:
                    t2 = theta_val
                else:
                    t1 = theta_val
                if torch.abs(value) < 1e-4*c or (t2 - t1) <= 1e-6*t2:
                    break
            theta_init = theta_val

        if not self.use_nn:
            return theta_init.to(P_pred.dtype)

        # Implicit function theorem w.r.t. BOTH c and P_pred:
        # d theta = -(dg/dc dc + dg/dP dP) / (dg/dtheta). Dropping dg/dP made BPTT explode (~1e9).
        A = I_n - theta_init*P64
        g = torch.trace(torch.linalg.inv(A) - I_n) + torch.linalg.slogdet(A)[1] - self.c.double()
        with torch.no_grad():
            M = torch.linalg.inv(A)
            dg_dtheta = torch.trace(M @ P @ M - M @ P).clamp(min=1e-12)

        return (theta_init - (g - g.detach()) / dg_dtheta).to(P_pred.dtype)

    # Computation of the REKF
    def fnREKF(self, train: bool = False):

        if self.use_nn:
            if self.use_gru:
                self.nn.init_hidden()
            else:
                self.nn.previous_output = torch.zeros(1, 1)

        # Setting the NN to training or evaluation
        if self.use_nn:
            if train:
                self.nn.train()
            else:
                self.nn.eval()

            self.c_array = []
            

        self.Xrekf_prev = self.x0.squeeze(0).clone()
        self.y_prev = torch.zeros(self.p)
        self.Xn_prev = torch.zeros(self.n)
        self.V_prev = self.V0.clone()

        if self.predict_first:
            F0 = self.fnComputeJacobianF(self.Xrekf_prev)
            self.Xrekf_prev = torch.squeeze(self.model.f(self.Xrekf_prev))
            self.V_prev = F0 @ self.model.m2x_0 @ F0.T + self.Q

        self.Xrekf = torch.zeros(self.n, self.T + 1)
        self.Xn = torch.zeros(self.n, self.T)
        self.V = torch.zeros(self.n, self.n, self.T + 1)
        self.A = torch.zeros(self.n, self.n, self.T)
        self.C = torch.zeros(self.p, self.n, self.T)
        self.th = torch.zeros(self.T)
        start = time.time()

        # Forward Step
        for i in range(0, self.T):

            # C_t
            self.C = self.C.clone()
            self.C[:, :, i] = self.fnComputeJacobianH(self.Xrekf_prev)

            # L_t

            L = self.V_prev @ torch.transpose(self.C[:, :, i], 0, 1) @ torch.linalg.solve(
                self.C[:, :, i] @ self.V_prev @ torch.transpose(self.C[:, :, i], 0, 1) + self.R, torch.eye(self.p))

            # h(\hat x_t)
            hn = self.model.h(self.Xrekf_prev)

            # \hat x_t|t
            self.Xn = self.Xn.clone()
            self.Xn[:, i] = self.Xrekf_prev + (L @ (self.y[:, i] - hn))

            # A_t
            self.A = self.A.clone()
            self.A[:, :, i] = self.fnComputeJacobianF(self.Xn[:, i])

            # \hat x_t+1
            self.Xrekf = self.Xrekf.clone()
            self.Xrekf[:, i + 1] = torch.squeeze(self.model.f(self.Xn[:, i]))

            # P_t+1
            P = self.A[:, :, i] @ self.V_prev @ torch.transpose(self.A[:, :, i], 0, 1) - self.A[:, :,i] @ self.V_prev @ torch.transpose(self.C[:, :, i], 0, 1) @ torch.linalg.solve(self.C[:, :, i] @ self.V_prev @ torch.transpose(self.C[:, :, i], 0, 1) + self.R,torch.eye(self.p)) @ self.C[:, :, i] @ self.V_prev @ torch.transpose(self.A[:, :, i], 0, 1) + self.Q

            if self.use_nn:
                # Compute input features F1,F2,F3,F4
                self.f1 = self.y[:,i] - self.y_prev
                self.f2 = self.y[:, i] - hn
                self.f3 = self.Xn[:,i] - self.Xn_prev
                self.f4 = self.Xn[:, i] - self.Xrekf_prev

                # Stacking input features [F1, F2, F4]
                if self.input_feat_mode == 0:
                    input_features = self.f2
                elif self.input_feat_mode == 1:
                    input_features = torch.cat([self.f1, self.f2, self.f4], dim=0)
                elif self.input_feat_mode == 2:
                    input_features = torch.cat([self.f1, self.f3, self.f4], dim=0)
                elif self.input_feat_mode == 4:
                    input_features = torch.cat([self.f2, self.f4], dim=0)
                else:
                    input_features = torch.cat([self.f1, self.f2, self.f3, self.f4], dim=0)

                # Forward Step
                self.c = self.nn(input_features)

                self.c_array.append(self.c.item())

            if self.c == 0 and not self.use_nn:
                self.th[i] = 0.0
                self.V[:, :, i + 1] = P
            else:
                # th_t
                self.th = self.th.clone()
                self.th[i] = self.fnComputeTheta(P)

                # V_t+1
                self.V = self.V.clone()
                self.V[:, :, i + 1] = torch.linalg.solve(
                torch.linalg.solve(P, torch.eye(self.n)) - self.th[i] * torch.eye(self.n), torch.eye(self.n))
            
            self.V_prev = self.V[:, :, i + 1]

            # Update Xrekf_prev
            self.Xrekf_prev = self.Xrekf[:, i + 1]

            # Update Xn_prev
            self.Xn_prev = self.Xn[:, i]

            # Update y_prev
            self.y_prev = self.y[:,i]

        end = time.time()
        t = end - start

        if self.use_nn:
            return [self.Xn, self.c_array, self.V, t]
        else:
            return [self.Xn, self.V, t]