# -*- coding: utf-8 -*-
"""
Simplified evaluation script to test different replanning horizons
and identify the best configuration for closed-loop DiT performance.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from hopper import HopperEnv
from plots import traj_comparison
from dit_utils import State_Normalizer, set_seed, load_dataset
from DiT_SA import SA_ODE, SA_Planner

# Set random seed for reproducibility
set_seed(0)

# Hyperparameters
plot_height = False
device = "cpu"
H = 32  # prediction horizon
model_size = {"d_model": 128, "n_heads": 4, "depth": 4}
mode = "full"

# Test different replanning horizons
replanning_horizons = [32, 16, 8, 4]

print("Setting up environment and models...")

# Environment setup
env = HopperEnv()
N_trajs = 500
obs, act = load_dataset(f"datasets/{mode}_{N_trajs}trajs_40steps")
obs = torch.FloatTensor(obs[:, :39]).to(device)
act = torch.FloatTensor(act[:, :39]).to(device)

# Normalization
normalizer = State_Normalizer(obs)
nor_obs = normalizer.normalize(obs)
x = torch.cat([nor_obs, act], dim=-1)
sigma_data = x.std().item()

print("Loading models...")

# Load unconditional model
ode = SA_ODE(env, sigma_data, device=device, N=5, **model_size, horizon=H)
assert ode.load(extra=f"_{mode}")
planner = SA_Planner(env, ode, normalizer)

print("Models loaded successfully!")

# Initial trajectory
traj_id = 0
true_traj = obs[traj_id]
s0 = true_traj[0].reshape(1, env.state_size)

def safe_trajectory_comparison(pred, actual):
    """Safely compare trajectories of potentially different lengths"""
    if pred is None or actual is None:
        return None, None, None
    
    # Get minimum length to avoid broadcasting errors
    min_length = min(pred.shape[0], actual.shape[0])
    
    # Truncate both trajectories to the same length
    pred_truncated = pred[:min_length]
    actual_truncated = actual[:min_length]
    
    # Calculate MSE on the truncated trajectories
    mse_error = torch.mean((pred_truncated - actual_truncated) ** 2).item()
    
    return pred_truncated, actual_truncated, mse_error

def extract_reward(reward_data):
    """Safely extract reward value from various data types"""
    if isinstance(reward_data, (list, np.ndarray)):
        if len(reward_data) > 0:
            return float(reward_data[0])
        else:
            return 0.0
    elif isinstance(reward_data, torch.Tensor):
        return reward_data.item()
    else:
        return float(reward_data)

def evaluate_replanning_horizon(replan_horizon, n_samples=8):
    """Evaluate performance with a specific replanning horizon"""
    print(f"\nTesting replanning horizon: {replan_horizon}")
    
    try:
        pred, actions, actual, reward = planner.best_traj(
            s0, traj_len=40, replan_horizon=replan_horizon, n_samples_per_s0=n_samples
        )
        
        if type(pred) == list:
            pred = pred[0]
            actual = actual[0]
        
        # Safely handle trajectory comparison
        pred_safe, actual_safe, mse_error = safe_trajectory_comparison(pred, actual)
        
        if pred_safe is not None:
            # Safely extract reward
            reward_value = extract_reward(reward)
            
            print(f"    ✓ Trajectory lengths: pred={pred.shape[0]}, actual={actual.shape[0]}")
            print(f"    ✓ Safe comparison length: {pred_safe.shape[0]}")
            print(f"    ✓ MSE Error: {mse_error:.6f}")
            print(f"    ✓ Reward: {reward_value:.6f}")
            
            return pred_safe, actual_safe, reward_value, mse_error
        else:
            print(f"    ✗ Failed to create safe comparison")
            return None, None, None, None
        
    except Exception as e:
        print(f"    ✗ Error in evaluation: {e}")
        return None, None, None, None

# Main evaluation loop
print(f"\n{'='*60}")
print("EVALUATING DIFFERENT REPLANNING HORIZONS")
print(f"{'='*60}")

results = {}

for replan_h in replanning_horizons:
    print(f"\n{'='*40}")
    print(f"Testing replanning horizon: {replan_h}")
    print(f"{'='*40}")
    
    # Test with different numbers of samples
    for n_samples in [8, 16, 32]:
        print(f"\n--- Testing with {n_samples} samples ---")
        
        pred, actual, reward, mse = evaluate_replanning_horizon(replan_h, n_samples)
        
        if pred is not None:
            results[replan_h] = {
                'pred': pred,
                'actual': actual,
                'reward': reward,
                'mse': mse,
                'n_samples': n_samples
            }
            print(f"  ✓ Successfully evaluated replan_h={replan_h}, n_samples={n_samples}")
            break  # Move to next replanning horizon if successful
        else:
            print(f"  ✗ Failed to evaluate replan_h={replan_h}, n_samples={n_samples}")

# Summary of results
print(f"\n{'='*60}")
print("SUMMARY OF RESULTS")
print(f"{'='*60}")

for replan_h in replanning_horizons:
    if replan_h in results:
        print(f"Replanning Horizon {replan_h}:")
        print(f"  MSE Error: {results[replan_h]['mse']:.6f}")
        print(f"  Reward: {results[replan_h]['reward']:.6f}")
        print(f"  N Samples: {results[replan_h]['n_samples']}")
    else:
        print(f"Replanning Horizon {replan_h}: FAILED")

# Find best performing configuration
if results:
    # Find best by MSE (trajectory quality)
    best_mse_replan_h = min(results.keys(), key=lambda x: results[x]['mse'])
    
    # Find best by reward (task performance)
    best_reward_replan_h = max(results.keys(), key=lambda x: results[x]['reward'])
    
    print(f"\n🎯 BEST PERFORMING CONFIGURATIONS:")
    print(f"   Best MSE (trajectory quality): replan_h={best_mse_replan_h}")
    print(f"     MSE Error: {results[best_mse_replan_h]['mse']:.6f}")
    print(f"     Reward: {results[best_mse_replan_h]['reward']:.6f}")
    
    print(f"   Best Reward (task performance): replan_h={best_reward_replan_h}")
    print(f"     MSE Error: {results[best_reward_replan_h]['mse']:.6f}")
    print(f"     Reward: {results[best_reward_replan_h]['reward']:.6f}")
    
    # Plot the best MSE configuration
    print(f"\n📊 Plotting best MSE configuration...")
    best_pred = results[best_mse_replan_h]['pred']
    best_actual = results[best_mse_replan_h]['actual']
    
    traj_comparison(env, best_pred, "sampled", best_actual, "actual", 
                    horizon=int(best_mse_replan_h),
                    title=f"Best MSE: replan_h={best_mse_replan_h} (MSE: {results[best_mse_replan_h]['mse']:.6f})", 
                    plot_height=plot_height)
    
    # Also plot the best reward configuration
    print(f"\n📊 Plotting best reward configuration...")
    best_pred_reward = results[best_reward_replan_h]['pred']
    best_actual_reward = results[best_reward_replan_h]['actual']
    
    traj_comparison(env, best_pred_reward, "sampled", best_actual_reward, "actual", 
                    horizon=int(best_reward_replan_h),
                    title=f"Best Reward: replan_h={best_reward_replan_h} (Reward: {results[best_reward_replan_h]['reward']:.6f})", 
                    plot_height=plot_height)
    
else:
    print("\n❌ No successful evaluations. Check error messages above.")

print(f"\n{'='*60}")
print("EVALUATION COMPLETE")
print(f"{'='*60}")
