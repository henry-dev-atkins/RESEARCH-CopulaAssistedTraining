"""
CAT Analysis Module

This module provides comprehensive analysis tools for CopulaAssistedTraining experiments.

Main Components:
- ExperimentDataExtractor: Extract and process experiment runs from folders
- ExperimentVisualizer: Create all visualization plots specified in README.md
- analyze_experiments: Complete analysis pipeline script

Usage:
    from cat.analysis import ExperimentDataExtractor, ExperimentVisualizer
    
    extractor = ExperimentDataExtractor("path/to/experiments")
    runs = extractor.extract_runs()
    
    visualizer = ExperimentVisualizer(extractor)
    visualizer.create_all_plots()

Command Line:
    python -m cat.analysis.analyze_experiments path/to/experiments --save-plots
"""

from .analysis_framework import ExperimentDataExtractor, ExperimentRun
from .visualization import ExperimentVisualizer

__all__ = [
    'ExperimentDataExtractor',
    'ExperimentRun', 
    'ExperimentVisualizer'
]