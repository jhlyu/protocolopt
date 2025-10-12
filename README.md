# Thermodynamic Protocol Optimization
This repository implements machine-learning-based optimization of nonequilibrium protocols for bit erasure and bit flip operations. It combines stochastic thermodynamics and gradient-based learning using PyTorch.

# Requirments
PyTorch, NumPy, PyYAML, Matplotlib
# Qucik Start

For different tasks:

  ```python biterase_main.py config_erase.yaml```

  ```python move_main.py config_move.yaml```

  ```python bitflip_main.py config_bitflip.yaml```


# Reproduction

We use bitflip as an example. Other tasks are slightly different. After running, a directory named ```results/``` will be created at the repo root.  
## What you’ll see in ```results/```

```
results/
    ├── checkpoint_00001/           # Early training snapshot
    ├── checkpoint_00100/
    ├── checkpoint_00200/
    ├── checkpoint_00300/
    ├── checkpoint_00400/
    ├── config.yaml                 # Configuration file used for this run
    ├── plots/                      # Generated training and evaluation figures
    ├── training_metrics.json       # Recorded losses and protocol parameter history
    ├── work_checkpoint.pt          # Saved protocol parameters and optimizer state at the final step
    ├── work_error_list.json        # Work values and error statistics evaluated on validation data

```

## Configuration

In ```config_flip.yaml```, you'll see

`simulation_params:`

| Parameter   | Description                               | Default |
| ----------- | ----------------------------------------- | ------- |
| `dt`        | Time step size for integration            | `0.001` |
| `num_steps` | Number of simulation steps per trajectory | `1000`  |
| `gamma`     | Friction coefficient                      | `0.1`   |
| `mass`      | Particle mass                             | `1.0`   |
| `beta`      | Inverse temperature ( \beta = 1 / k_B T ) | `1.0`   |

`training_params:`
| Parameter             | Description                                 | Default |
| --------------------- | ------------------------------------------- | ------- |
| `alpha`               | $\alpha_1$   | `1.0`   |
| `alpha_1`             | Variance penalties not used in bitflip  | `0.0`   |
| `alpha_2`             | $\alpha_W$| `0.1`   |
| `learning_rate`       | Initial learning rate                       | `0.1`   |
| `batch_size`          | Number of trajectories per training batch   | `5000`  |
| `training_iterations` | Number of training iterations               | `400`   |


`protocol_params:`
| Parameter          | Description                                                | Default        |
| ------------------ | ---------------------------------------------------------- | -------------- |
| `num_coefficients` | Number of breaking points for protocol parameterization | `10`           |
| `a_endpoints`      | Start and end values for (a_t) control parameter           | `[10.0, 10.0]` |
| `b_endpoints`      | Start and end values for (b_t) control parameter           | `[20.0, 20.0]` |
| `c_endpoints`      | Start and end values for (c_t) control parameter (useless in bitflip)           | `[0.0, 0.0]`   |

I/O and Training Options:

| Parameter              | Description                                         | Default        |
| ---------------------- | --------------------------------------------------- | -------------- |
| `save_directory`       | Directory where results are stored                  | `"./results/"` |
| `initialize_to_mc`     | If `True`, initialize with momentum computing protocol (Only in bitflip)| `False`        |
| `use_work_target`      | If `True`, optimize using work-target objective     | `False`        |
| `use_adaptive_lr`      | If `True`, apply adaptive learning rate schedule    | `True`         |
| `report_frequency`     | Iteration interval for printing logs                | `10`           |
| `checkpoint_frequency` | Save model checkpoint every N iterations            | `100`          |
| `plot_frequency`       | Plot results every N iterations                     | `200`          |


## Visualization

In `flip_plot.py` at the repo root, we have several plot options:

```
def plot_all():
    protocol_plot()
    loss_plot()
    position_traj_plot()
    phase_traj_plot()
    initial_final_distribution_plot()
    #work_distribution_plot()
    #phase_animation_plot()
    #position_animation_plot()
```

| Function                                 | Description                                                                                    |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `protocol_plot()`                        | Plots the optimized control parameters ( a_t, b_t ) as functions of time.                 |
| `loss_plot()`                            | Displays training loss curves, including mean, work, var, and work components over iterations.    |
| `position_traj_plot()`                   | Visualizes representative x trajectories sampled during validation.         |
| `phase_traj_plot()`                      | Visualizes representative x,v trajectories sampled during validation.            |
| `initial_final_distribution_plot()`      | Compares probability distributions before and after the optimized protocol. |
| `work_distribution_plot()` *(optional)*  | Shows the work histogram across sampled trajectories. Uncomment in code to enable.             |
| `phase_animation_plot()` *(optional)*    | Creates an animation of phase-space evolution. Useful for presentations.                       |
| `position_animation_plot()` *(optional)* | Generates an animation of position trajectories over time (slow).                                     |

# Citation

If you use this work, please cite:

```
@article{lyu2025optimal,
  title={Optimal Computation from Fluctuation Responses},
  author={Lyu, Jinghao and Ray, Kyle J and Crutchfield, James P},
  journal={arXiv preprint arXiv:2510.03900},
  year={2025}
}
```

