#!/usr/bin/env python3
"""
Script to collect summary_statistics.csv files from experiment folders
and organize them in a collated_summaries directory.

The script looks for experiments/*/analysis_output/summary_statistics.csv files
and copies them to collated_summaries/{experiment_name}.csv.
"""

import os
import shutil
from pathlib import Path
from typing import List, Tuple


def find_summary_files(experiments_dir: str) -> List[Tuple[str, str]]:
    """
    Find all summary_statistics.csv files in experiment folders.
    
    Args:
        experiments_dir: Path to the experiments directory
        
    Returns:
        List of tuples (experiment_name, file_path) for found summary files
    """
    experiments_path = Path(experiments_dir)
    found_files = []
    
    if not experiments_path.exists():
        raise FileNotFoundError(f"Experiments directory not found: {experiments_dir}")
    
    # Iterate through all subdirectories in experiments folder
    for experiment_folder in experiments_path.iterdir():
        if experiment_folder.is_dir() and experiment_folder.name != "experiments_old":
            # Look for analysis_output/summary_statistics.csv
            summary_file = experiment_folder / "analysis_output" / "summary_statistics.csv"
            
            if summary_file.exists():
                found_files.append((experiment_folder.name, str(summary_file)))
                print(f"Found: {experiment_folder.name} -> {summary_file}")
            else:
                print(f"Missing summary file for: {experiment_folder.name}")
    
    return found_files


def create_collated_directory(base_dir: str, collated_dir_name: str = "collated_summaries") -> str:
    """
    Create the collated summaries directory.
    
    Args:
        base_dir: Base directory (repository root)
        collated_dir_name: Name of the collated directory
        
    Returns:
        Path to the created collated directory
    """
    collated_path = Path(base_dir) / collated_dir_name
    collated_path.mkdir(exist_ok=True)
    print(f"Created/verified collated directory: {collated_path}")
    return str(collated_path)


def copy_summary_files(summary_files: List[Tuple[str, str]], collated_dir: str) -> None:
    """
    Copy summary files to the collated directory with proper naming.
    
    Args:
        summary_files: List of (experiment_name, file_path) tuples
        collated_dir: Path to the collated directory
    """
    collated_path = Path(collated_dir)
    
    for experiment_name, file_path in summary_files:
        # Create destination filename: experiment_name.csv
        dest_filename = f"{experiment_name}.csv"
        dest_path = collated_path / dest_filename
        
        try:
            shutil.copy2(file_path, dest_path)
            print(f"Copied: {experiment_name} -> {dest_filename}")
        except Exception as e:
            print(f"Error copying {experiment_name}: {e}")


def validate_copied_files(summary_files: List[Tuple[str, str]], collated_dir: str) -> None:
    """
    Validate that all files were copied correctly.
    
    Args:
        summary_files: List of (experiment_name, file_path) tuples
        collated_dir: Path to the collated directory
    """
    collated_path = Path(collated_dir)
    print("\n" + "="*50)
    print("VALIDATION RESULTS")
    print("="*50)
    
    success_count = 0
    total_count = len(summary_files)
    
    for experiment_name, original_file in summary_files:
        dest_filename = f"{experiment_name}.csv"
        dest_path = collated_path / dest_filename
        
        if dest_path.exists():
            original_size = os.path.getsize(original_file)
            copied_size = os.path.getsize(dest_path)
            
            if original_size == copied_size:
                print(f"✓ {experiment_name}.csv - Size: {copied_size} bytes")
                success_count += 1
            else:
                print(f"✗ {experiment_name}.csv - Size mismatch: {original_size} vs {copied_size}")
        else:
            print(f"✗ {experiment_name}.csv - File not found")
    
    print(f"\nSummary: {success_count}/{total_count} files successfully copied")
    
    # List all files in collated directory
    print(f"\nFiles in {collated_dir}:")
    for file_path in sorted(collated_path.glob("*.csv")):
        size = os.path.getsize(file_path)
        print(f"  {file_path.name} - {size} bytes")


def main() -> None:
    """Main function to execute the collation process."""
    # Set up paths
    repo_root = Path(__file__).parent
    experiments_dir = repo_root / "experiments"
    
    print("Starting summary statistics collation...")
    print(f"Repository root: {repo_root}")
    print(f"Experiments directory: {experiments_dir}")
    
    try:
        # Find all summary files
        summary_files = find_summary_files(str(experiments_dir))
        
        if not summary_files:
            print("No summary_statistics.csv files found!")
            return
        
        print(f"\nFound {len(summary_files)} summary files")
        
        # Create collated directory
        collated_dir = create_collated_directory(str(repo_root))
        
        # Copy files
        print("\nCopying files...")
        copy_summary_files(summary_files, collated_dir)
        
        # Validate results
        validate_copied_files(summary_files, collated_dir)
        
        print(f"\nCollation complete! Files available in: {collated_dir}")
        
    except Exception as e:
        print(f"Error during collation: {e}")
        raise


if __name__ == "__main__":
    main()