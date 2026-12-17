# RT-KalmanNet: learning the robustness tolerance of a Kalman filter

University project by [Francesco Visentini](https://github.com/fvisentini03-a11y), [Davide Quartucci](https://github.com/Quuartu) and [Manuel Tonini](https://github.com/matrimanuel), with the collaboration of [Shenglun Yi](https://yishenglun.github.io/).

A recurrent network learns, at every time step, the tolerance $c_t$ of a Robust Extended Kalman Filter (REKF), while the filter equations stay model-based.

## Origin of the code

- The base is [KalmanNet](https://github.com/KalmanNet/KalmanNet_TSP) (Revach et al.).
- Initial modifications towards RT-KalmanNet (robust filtering) were provided by [Shenglun Yi](https://yishenglun.github.io/) (National University of Defense Technology, previously University of Padova).
- Our work on top of it is visible in the commit history.

## Method

The REKF guards against model mismatch by inflating the predicted covariance $P_t$:

$$V_t = \left(P_t^{-1} - \theta_t I\right)^{-1}$$

where $\theta_t$ solves

$$\mathrm{tr}\left[(I-\theta_t P_t)^{-1} - I\right] + \log\det(I-\theta_t P_t) = c_t .$$

With $c_t = 0$ it reduces to the EKF. RT-KalmanNet outputs $c_t \in [10^{-8}, 10]$ from four filter features (observation, innovation, forward-evolution and forward-update differences), and is trained with backpropagation through time.

## Tasks

1. Train RT-KalmanNet with BPTT.
2. Replace the core network with a GRU.
3. Compare the learned $c_t$ with the true one (constant and slowly varying) on least-favorable data from a constant-velocity model.
4. Compare EKF, REKF, KalmanNet, RT-KalmanNet (MLP) and RT-KalmanNet (GRU) on a non-linear model.

## Results

### Learned vs true tolerance (Task 3)

GRU core on least-favorable data from the constant-velocity model.

![Learned and true tolerance](docs/figures/task3_ct.png)

- Constant case: after the first 20 steps the learned $c$ averages 0.285, against a true value of 0.278.
- Slowly varying case: the mean learned $c_t$ is close to the true profile (mean absolute gap 0.009, maximum 0.038).
- Limitation: all trajectories share the same $c_t$ profile and the MSE is very flat in $c$. These plots show that the GRU learned that profile in time, not that it estimates $c_t$ from the measurements.

### Filter comparison on the non-linear model (Task 4)

Synthetic non-linear model, partial model information, test MSE in dB (lower is better), $q^2/r^2 = -20$ dB.

| $1/r^2$ [dB] | EKF | REKF | RT-KNet (MLP) | RT-KNet (GRU) | KalmanNet |
|---:|---:|---:|---:|---:|---:|
| -12.04 | -2.13 | -1.88 | -2.17 | -2.08 | **-6.64** |
| -6.02 | -6.55 | -6.49 | -6.59 | -6.58 | **-13.36** |
| 0 | -8.37 | -8.59 | -9.31 | -9.37 | **-19.26** |
| 20 | -8.74 | -9.01 | -17.52 | -17.50 | **-32.82** |
| 40 | -8.75 | -9.02 | -19.87 | -19.52 | **-46.61** |

![MSE vs 1/r^2](docs/figures/task4_mse_vs_snr.png)

- At 20 and 40 dB, learning $c_t$ gains about 9-11 dB over EKF and REKF.
- MLP and GRU cores perform similarly (within 0.4 dB).
- KalmanNet is best throughout: it learns the whole gain, not a single scalar. It was also trained on more data (1000 trajectories against 100).
- With full model information all model-based filters coincide and KalmanNet is within 0.12 dB of them.

Full tables, other Task 3 runs and computational times are in [Summary_of_the_Results.pdf](Summary_of_the_Results.pdf). Printouts of the Task 3 runs are in [`Results/`](Results).

## Layout

| Path | Content |
|---|---|
| `CODE/RT_KFNET/main_Robust_KNet.ipynb` | Main notebook (training and evaluation) |
| `CODE/RT_KFNET/RobustKalmanPY/` | REKF and RT-KalmanNet filter |
| `CODE/RT_KFNET/KNet/` | Networks: MLP, GRU, KalmanNet |
| `CODE/RT_KFNET/Simulations/` | System models and settings |
| `CODE/LF_DATA/` | MATLAB least-favorable data and generator |
| `CODE/REKF/` | MATLAB REKF |

## Run

Python 3.10.

```bash
cd CODE/RT_KFNET
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook main_Robust_KNet.ipynb
```

In the notebook, `PARTIAL_INFO` switches between full and partial model knowledge (the default is `True`, as in the table above; the saved cell outputs come from a full-information run). Task 3 reads `CODE/LF_DATA/data.mat` and `data_cvar.mat`.

## References

- G. Revach, N. Shlezinger, X. Ni, A. L. Escoriza, R. J. G. van Sloun, Y. C. Eldar, "KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics", *IEEE Transactions on Signal Processing*, vol. 70, 2022. [arXiv:2107.10043](https://arxiv.org/abs/2107.10043)
- S. Yi, "RT-KalmanNet: A Robust Tailored Neural Network Aided Kalman Filtering Approach", slides, DEI, University of Padova, 2025.
- S. Yi, X. Jin, Z. Wang, Z. Liu, M. Zorzi, "Data-driven robust UAV position estimation in GPS signal-challenged environment".
- I. Sutskever, *Training Recurrent Neural Networks*, PhD thesis, University of Toronto, 2013.
- J. Chung, C. Gulcehre, K. Cho, Y. Bengio, "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling", 2014. [arXiv:1412.3555](https://arxiv.org/abs/1412.3555)
