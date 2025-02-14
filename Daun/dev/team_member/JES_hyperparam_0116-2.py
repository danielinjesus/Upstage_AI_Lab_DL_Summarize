# 이게 코드도 같이날라가서 가장 최근에 저장해둔게 날라갔어용
# 이게 parameter automation 코드인데.
# 다른 부분은 동일합니다.
def main(config, param_combination=None):
    if param_combination:
        
        config['training']['learning_rate'] = param_combination['learning_rate']
        config['training']['per_device_train_batch_size'] = param_combination['per_device_train_batch_size']
        config['inference']['num_beams'] = param_combination['num_beams']
        config['training']['warmup_ratio'] = param_combination['warmup_ratio']
        config['training']['num_train_epochs'] = param_combination['num_train_epochs']
        
        
        config['wandb']['name'] = f"JES_{config['general']['model_name']}_{kr_time}_lr{param_combination['learning_rate']}_bs{param_combination['per_device_train_batch_size']}"
    
def run_parameter_optimization(config):
    experiment_dir = os.path.join(config['general']['output_dir'], 'parameter_optimization')
    os.makedirs(experiment_dir, exist_ok=True)
    
   
    param_combinations = generate_parameter_combinations()
    
    best_metrics = []
    for i, params in enumerate(param_combinations):
        print(f"\nRunning experiment {i+1}/{len(param_combinations)}")
        print(f"Parameters: {params}")    try:
            # Run training with current parameter combination
            best_metric = main(config.copy(), params)
            
            # Save experiment results
            experiment_result = {
                'parameters': params,
                'metrics': best_metric,
                'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S")
            }
            best_metrics.append(experiment_result)
            
            # Save results after each experiment
            results_file = os.path.join(experiment_dir, 'optimization_results.json')
            with open(results_file, 'w') as f:
                json.dump(best_metrics, f, indent=4)
                
            print(f"Experiment {i+1} completed. Best metric: {best_metric}")
            
        except Exception as e:
            print(f"Error in experiment {i+1}: {str(e)}")
            continue
    
    if best_metrics:
        best_experiment = max(best_metrics, key=lambda x: x['metrics']['combined_score'])
        print("\nBest Parameter Combination:")
        print(json.dumps(best_experiment, indent=4))
        
        
        best_params_file = os.path.join(experiment_dir, 'best_parameters.json')
        with open(best_params_file, 'w') as f:
            json.dump(best_experiment, f, indent=4)
    
    return best_metrics
def generate_parameter_combinations():
    param_grid = {
        "learning_rate": [5e-5, 1e-5],
        "gradient_accumulation_steps": [1, 2],
        "num_beams": [4, 6],
        "warmup_ratio": [0.1, 0.2],
        "num_train_epochs": [5, 10]
    }
    
    # Get all possible combinations
    keys = param_grid.keys()
    values = param_grid.values()
    combinations = list(product(*values))
    
    # Convert to list of dictionaries
    param_combinations = []
    for combo in combinations:
        param_dict = dict(zip(keys, combo))
        param_combinations.append(param_dict)
    
    return param_combinations
if __name__ == "__main__":
    run_parameter_optimization(loaded_config)