def clean_cuda_cache():
    """Clean up CUDA cache to prevent OOM errors"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        print("CUDA cache cleaned")
def main(config, param_combination=None):
    """
    Main training function that can accept parameter overrides
    """
    # Clean up CUDA cache before starting new training run
    clean_cuda_cache()
    if param_combination:
        # Override config with the current parameter combination
        config['training']['learning_rate'] = param_combination['learning_rate']
        # ... (rest of parameter overrides)
def run_parameter_optimization(config):
    """
    Run training with different parameter combinations and track results
    """
    # Create directory for experiment results
    experiment_dir = os.path.join(config['general']['output_dir'], 'parameter_optimization')
    os.makedirs(experiment_dir, exist_ok=True)
    # Generate parameter combinations
    param_combinations = generate_parameter_combinations()
    best_metrics = []
    for i, params in enumerate(param_combinations):
        print(f"\nRunning experiment {i+1}/{len(param_combinations)}")
        print(f"Parameters: {params}")
        try:
            # Clean up CUDA cache before each experiment
            clean_cuda_cache()
            # Run training with current parameter combination
            best_metric = main(config.copy(), params)
            # Save experiment results
            experiment_result = {
                'parameters': params,
                'metrics': best_metric,
                'timestamp': config['general']['run_time']
            }
            best_metrics.append(experiment_result)
            # Save results after each experiment
            results_file = os.path.join(experiment_dir, 'optimization_results.json')
            with open(results_file, 'w') as f:
                json.dump(best_metrics, f, indent=4)
            print(f"Experiment {i+1} completed. Best metric: {best_metric}")
        except Exception as e:
            print(f"Error in experiment {i+1}: {str(e)}")
            # Clean up CUDA cache even if experiment fails
            clean_cuda_cache()
            continue