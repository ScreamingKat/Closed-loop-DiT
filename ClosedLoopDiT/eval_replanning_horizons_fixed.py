# -*- coding: utf-8 -*-
"""
Fixed experimental evaluation script to test different replanning horizons
for improving closed-loop DiT performance.

This script handles the trajectory length mismatch issue and provides
proper error handling for different replanning configurations.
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
N_s0 = 16  # number of different initial states
N_samples = 8  # number of trajectories sampled per initial state
model_size = {"d_model": 128, "n_heads": 4, "depth": 4}
mode = "full"

# Test different replanning horizons
replanning_horizons = [32, 16, 8, 4]  # Test these values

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

# Load conditional model
cond_ode = SA_ODE(env, sigma_data, attr_dim=env.state_size, device=device,
                  N=5, **model_size, horizon=H)
assert cond_ode.load(extra=f"_{mode}")
cond_planner = SA_Planner(env, cond_ode, normalizer)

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

def evaluate_replanning_horizon(replan_horizon, n_samples=8):
    """Evaluate performance with a specific replanning horizon"""
    print(f"\nTesting replanning horizon: {replan_horizon}")
    
    # Test unconditional model with best_traj
    print("  Testing unconditional best_traj...")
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
            print(f"    ✓ Trajectory lengths: pred={pred.shape[0]}, actual={actual.shape[0]}")
            print(f"    ✓ Safe comparison length: {pred_safe.shape[0]}")
            print(f"    ✓ MSE Error: {mse_error:.6f}")
            print(f"    ✓ Reward: {reward:.6f}")
            
            return pred_safe, actual_safe, reward, mse_error, "unconditional"
        else:
            print(f"    ✗ Failed to create safe comparison")
            return None, None, None, None, "unconditional"
        
    except Exception as e:
        print(f"    ✗ Error in unconditional evaluation: {e}")
        return None, None, None, None, "unconditional"

def evaluate_conditional_model(replan_horizon):
    """Evaluate conditional model with closed_loop_traj"""
    print("  Testing conditional closed_loop_traj...")
    try:
        pred, actual, reward = cond_planner.closed_loop_traj(
            s0, traj_len=40, replan_horizon=replan_horizon
        )
        
        if type(pred) == list:
            pred = pred[0]
            actual = actual[0]
        
        # Safely handle trajectory comparison
        pred_safe, actual_safe, mse_error = safe_trajectory_comparison(pred, actual)
        
        if pred_safe is not None:
            print(f"    ✓ Trajectory lengths: pred={pred.shape[0]}, actual={actual.shape[0]}")
            print(f"    ✓ Safe comparison length: {pred_safe.shape[0]}")
            print(f"    ✓ MSE Error: {mse_error:.6f}")
            print(f"    ✓ Reward: {reward:.6f}")
            
            return pred_safe, actual_safe, reward, mse_error, "conditional"
        else:
            print(f"    ✗ Failed to create safe comparison")
            return None, None, None, None, "conditional"
        
    except Exception as e:
        print(f"    ✗ Error in conditional evaluation: {e}")
        return None, None, None, None, "conditional"

def plot_comparison(results, replanning_horizons):
    """Plot comparison of different replanning horizons"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Comparison of Different Replanning Horizons', fontsize=16)
    
    for i, replan_h in enumerate(replanning_horizons):
        row = i // 2
        col = i % 2
        ax = axes[row, col]
        
        if replan_h in results and results[replan_h]['pred'] is not None:
            pred = results[replan_h]['pred']
            actual = results[replan_h]['actual']
            
            # Plot trajectories
            timesteps = np.arange(pred.shape[0])
            ax.plot(timesteps, pred[:, 0].cpu().numpy(), 'b-', label='Predicted', linewidth=2)
            ax.plot(timesteps, actual[:, 0].cpu().numpy(), 'r-', label='Actual', linewidth=2)
            
            # Add vertical line for replanning horizon
            if replan_h < pred.shape[0]:
                ax.axvline(x=replan_h, color='g', linestyle='--', alpha=0.7, label=f'Replan at {replan_h}')
            
            ax.set_xlabel('Timesteps')
            ax.set_ylabel('Top angle (deg)')
            ax.set_title(f'Replanning Horizon: {replan_h} (MSE: {results[replan_h]["mse"]:.6f})')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, f'No data for\nreplan_h={replan_h}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'Replanning Horizon: {replan_h}')
    
    plt.tight_layout()
    plt.savefig('replanning_horizons_comparison_fixed.png', dpi=300, bbox_inches='tight')
    plt.show()

# Main evaluation loop
print(f"\n{'='*60}")
print("EVALUATING DIFFERENT REPLANNING HORIZONS (FIXED VERSION)")
print(f"{'='*60}")

results = {}

for replan_h in replanning_horizons:
    print(f"\n{'='*40}")
    print(f"Testing replanning horizon: {replan_h}")
    print(f"{'='*40}")
    
    # Test with different numbers of samples
    for n_samples in [8, 16, 32]:
        print(f"\n--- Testing with {n_samples} samples ---")
        
        try:
            # Test unconditional model
            pred, actual, reward, mse, model_type = evaluate_replanning_horizon(replan_h, n_samples)
            
            if pred is not None:
                results[replan_h] = {
                    'pred': pred,
                    'actual': actual,
                    'reward': reward,
                    'mse': mse,
                    'model_type': model_type,
                    'n_samples': n_samples
                }
                print(f"  ✓ Successfully evaluated replan_h={replan_h}, n_samples={n_samples}")
                
                # Also test conditional model for comparison
                print(f"\n  Testing conditional model for comparison...")
                cond_pred, cond_actual, cond_reward, cond_mse, cond_model_type = evaluate_conditional_model(replan_h)
                
                if cond_pred is not None:
                    print(f"  ✓ Conditional model also evaluated successfully")
                    print(f"  ✓ Conditional MSE: {cond_mse:.6f} vs Unconditional MSE: {mse:.6f}")
                    
                    # Store both results for comparison
                    results[f"{replan_h}_conditional"] = {
                        'pred': cond_pred,
                        'actual': cond_actual,
                        'reward': cond_reward,
                        'mse': cond_mse,
                        'model_type': cond_model_type,
                        'n_samples': n_samples
                    }
                
                break  # Move to next replanning horizon if successful
            else:
                print(f"  ✗ Failed to evaluate replan_h={replan_h}, n_samples={n_samples}")
                
        except Exception as e:
            print(f"  ✗ Exception occurred: {e}")
            continue

# Summary of results
print(f"\n{'='*60}")
print("SUMMARY OF RESULTS")
print(f"{'='*60}")

for replan_h in replanning_horizons:
    if replan_h in results:
        print(f"Replanning Horizon {replan_h}:")
        print(f"  MSE Error: {results[replan_h]['mse']:.6f}")
        print(f"  Reward: {results[replan_h]['reward']:.6f}")
        print(f"  Model Type: {results[replan_h]['model_type']}")
        print(f"  N Samples: {results[replan_h]['n_samples']}")
        
        # Check if conditional version exists
        cond_key = f"{replan_h}_conditional"
        if cond_key in results:
            print(f"  Conditional Model:")
            print(f"    MSE Error: {results[cond_key]['mse']:.6f}")
            print(f"    Reward: {results[cond_key]['reward']:.6f}")
    else:
        print(f"Replanning Horizon {replan_h}: FAILED")

# Find best performing configuration
if results:
    # Filter out conditional results for best unconditional
    unconditional_results = {k: v for k, v in results.items() if not k.endswith('_conditional')}
    
    if unconditional_results:
        best_replan_h = min(unconditional_results.keys(), key=lambda x: unconditional_results[x]['mse'])
        print(f"\n🎯 BEST PERFORMING UNCONDITIONAL CONFIGURATION:")
        print(f"   Replanning Horizon: {best_replan_h}")
        print(f"   MSE Error: {unconditional_results[best_replan_h]['mse']:.6f}")
        print(f"   Reward: {unconditional_results[best_replan_h]['reward']:.6f}")
        
        # Plot comparison
        print(f"\n📊 Generating comparison plots...")
        plot_comparison(results, replanning_horizons)
        
        # Save best configuration
        print(f"\n💾 Best configuration saved to 'replanning_horizons_comparison_fixed.png'")
        
        # Test the best configuration with detailed plotting
        print(f"\n🔍 Testing best configuration with detailed analysis...")
        best_pred = unconditional_results[best_replan_h]['pred']
        best_actual = unconditional_results[best_replan_h]['actual']
        
        traj_comparison(env, best_pred, "sampled", best_actual, "actual", 
                        horizon=int(best_replan_h),
                        title=f"Best Configuration: replan_h={best_replan_h} (MSE: {unconditional_results[best_replan_h]['mse']:.6f})", 
                        plot_height=plot_height)
        
        # Also show conditional vs unconditional comparison if available
        cond_key = f"{best_replan_h}_conditional"
        if cond_key in results:
            print(f"\n🔄 Comparing conditional vs unconditional for best horizon...")
            cond_pred = results[cond_key]['pred']
            cond_actual = results[cond_key]['actual']
            
            traj_comparison(env, cond_pred, "conditional", cond_actual, "actual", 
                            horizon=int(best_replan_h),
                            title=f"Conditional Model: replan_h={best_replan_h} (MSE: {results[cond_key]['mse']:.6f})", 
                            plot_height=plot_height)
    
else:
    print("\n❌ No successful evaluations. Check error messages above.")

print(f"\n{'='*60}")
print("EVALUATION COMPLETE")
print(f"{'='*60}")
