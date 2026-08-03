import os
import re
import pandas as pd
import numpy as np

# Predefined episode counts to map to
EPISODE_MAPPING = [3072, 9126, 6144, 18432, 12288, 36864]

def find_closest_episode_count(actual_count):
    """Find the closest predefined episode count to the actual count."""
    return min(EPISODE_MAPPING, key=lambda x: abs(x - actual_count))

def extract_log_info(log_path):
    """Extract relevant information from a log file."""
    results = []

    # Check if the log file is in a valid directory (1_sparse, 2_dense, or 3_full)
    valid_dir = False
    parts = log_path.split(os.sep)
    model_type = "unknown"

    for part in parts:
        if "1_sparse" in part:
            valid_dir = True
            model_type = "sparse"
            break
        elif "2_dense" in part:
            valid_dir = True
            model_type = "dense"
            break
        elif "3_full" in part:
            valid_dir = True
            model_type = "full"
            break

    if not valid_dir:
        return []  # Skip this log file

    # Extract seed from file path
    seed = None
    seed_pattern = r"_seed(\d+)"
    for part in parts:
        seed_match = re.search(seed_pattern, part)
        if seed_match:
            seed = int(seed_match.group(1))
            break

    try:
        with open(log_path, 'r') as f:
            lines = f.readlines()

        # Get the environment type (part before first "_" in the folder name)
        env_type = "unknown"
        for part in parts:
            if "_ppo_pixels" in part:
                # Extract the environment name (everything before the first "_")
                env_type = part.split("_")[0]
                break

        # Process the log lines
        for i, line in enumerate(lines):
            if "Evaluating model on" in line and i > 0:
                # Extract test environment
                eval_match = re.search(r"for environment (\w+)", line)
                if not eval_match:
                    continue

                test_env = eval_match.group(1)

                # Extract episodes, return and success rate from the next line
                if i + 1 < len(lines):
                    eval_line = lines[i + 1]
                    episode_match = re.search(r"(\d+) episodes .* Return ([\d\.\+\/-]+) and success rate ([\d\.\+\/-]+)", eval_line)

                    if episode_match:
                        episodes_actual = int(episode_match.group(1))
                        return_stats = episode_match.group(2)
                        success_stats = episode_match.group(3)

                        # Map to closest predefined episode count
                        episodes_mapped = find_closest_episode_count(episodes_actual)

                        # Parse return mean and std
                        return_parts = return_stats.split("+/-")
                        eval_return_mean = float(return_parts[0])
                        eval_return_std = float(return_parts[1]) if len(return_parts) > 1 else 0.0

                        # Parse success rate mean and std
                        success_parts = success_stats.split("+/-")
                        eval_success_mean = float(success_parts[0])
                        eval_success_std = float(success_parts[1]) if len(success_parts) > 1 else 0.0

                        # Add the OOD evaluation row
                        results.append({
                            "type": model_type,
                            "test_env": test_env,
                            "eval_type": "ood",
                            "seed": seed,
                            "episodes_actual": episodes_actual,
                            "episodes": episodes_mapped,
                            "return_mean": eval_return_mean,
                            "return_std": eval_return_std,
                            "success_mean": eval_success_mean,
                            "success_std": eval_success_std,
                            "log_path": log_path
                        })

                        # Extract training metrics from the previous line, regardless of episode count
                        if i > 0:
                            prev_line = lines[i - 1]

                            # Extract return mean and std
                            r_match = re.search(r"R:xsmM\s+([\d\.-]+)\s+[\d\.-]+\s+[\d\.-]+\s+[\d\.-]+", prev_line)
                            if r_match:
                                # Multiply by 100 as shown in the example
                                train_return_mean = float(r_match.group(1)) * 100
                            else:
                                print(f"Failed to extract return mean from: {prev_line}")
                                train_return_mean = 0.0

                            # Extract success rate using a more precise pattern
                            s_match = re.search(r"\|\s+S\s+([\d\.-]+)", prev_line)
                            if s_match:
                                # Multiply by 100 as shown in the example
                                train_success_rate = float(s_match.group(1)) * 100
                            else:
                                print(f"Failed to extract success rate from: {prev_line}")
                                train_success_rate = 0.0

                            # Add a separate row for train data
                            train_row = {
                                "type": model_type,
                                "test_env": env_type,  # Set test_env to env_type for train row
                                "eval_type": "train",  # This is explicitly a train row
                                "seed": seed,
                                "episodes_actual": episodes_actual,  # Use the same episode count
                                "episodes": episodes_mapped,  # Use the same mapped value
                                "return_mean": train_return_mean,
                                "return_std": 0.0,  # We don't have std in the example
                                "success_mean": train_success_rate,
                                "success_std": 0.0,  # No std for success rate in train metrics
                                "log_path": log_path
                            }
                            results.append(train_row)
    except Exception as e:
        print(f"Error processing {log_path}: {e}")

    return results

def find_log_files(root_dir):
    """Find all log.log files recursively starting from root_dir."""
    log_files = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        if "log.log" in filenames:
            # Only include if in a valid directory
            path_parts = dirpath.split(os.sep)
            if any("1_sparse" in part or "2_dense" in part or "3_full" in part for part in path_parts):
                log_files.append(os.path.join(dirpath, "log.log"))

    return log_files

def main():
    # Specify the root directory to start searching from
    root_dir = "."  # Current directory, change if needed

    # Find all log.log files
    log_files = find_log_files(root_dir)
    print(f"Found {len(log_files)} log files in valid directories (1_sparse, 2_dense, 3_full)")

    # Extract information from each log file
    all_results = []
    for log_file in log_files:
        results = extract_log_info(log_file)
        all_results.extend(results)

    print(f"Extracted information for {len(all_results)} entries")

    # Save results to CSV
    df = pd.DataFrame(all_results)
    if not df.empty:
        # Sort the DataFrame by type, eval_type, seed, and test_env for better readability
        df = df.sort_values(by=['type', 'eval_type', 'seed', 'test_env'])

        # Round numeric columns to 2 decimal places for better readability
        numeric_cols = ['return_mean', 'return_std', 'success_mean', 'success_std']
        df[numeric_cols] = df[numeric_cols].round(2)

        # Save to CSV
        df.to_csv("log_extraction_results.csv", index=False)
        print("\nResults saved to log_extraction_results.csv")

        # Display samples of each type
        print("\nSample of train data:")
        train_sample = df[df['eval_type'] == 'train'][['eval_type', 'test_env', 'seed', 'type', 'episodes',
                                                     'success_mean', 'success_std', 'return_mean', 'return_std']].head(5)
        print(train_sample.to_string(index=False))

        print("\nSample of ood data:")
        ood_sample = df[df['eval_type'] == 'ood'][['eval_type', 'test_env', 'seed', 'type', 'episodes',
                                                 'success_mean', 'success_std', 'return_mean', 'return_std']].head(5)
        print(ood_sample.to_string(index=False))

        # Calculate average success_mean by eval_type and test_env
        success_avg = df.groupby(['eval_type', 'test_env'])['success_mean'].mean().reset_index()
        print("\nAverage success_mean by eval_type and test_env (top 10):")
        print(success_avg.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
