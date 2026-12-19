
import csv
import os
from collections import OrderedDict


class Metrics:
    def __init__(self, config: dict):
        self.config = config
        self.name = config['name']
        self.save_path = config['output_path']
        self.data = []  # List to store all metric dictionaries
        self.all_keys = set()  # Track all unique keys across all dictionaries

    def append(self, new_row: dict):
        """
        Append a new row of metrics to the tracking list.
        
        Args:
            new_row (dict): Dictionary containing metric names as keys and values
        """
        if not isinstance(new_row, dict):
            raise ValueError("new_row must be a dictionary")
        
        # Store the row
        self.data.append(new_row.copy())
        
        # Update the set of all keys we've seen
        self.all_keys.update(new_row.keys())
    
    def save(self):
        """
        Save all accumulated metrics to a CSV file.
        Creates a table with all unique keys as columns, filling missing values with empty strings.
        """
        if not self.data:
            print("No data to save.")
            return
        
        # Ensure the output directory exists
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        
        # Sort keys for consistent column order
        sorted_keys = sorted(self.all_keys)
        
        # Write to CSV
        with open(self.save_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=sorted_keys, restval='')
            
            # Write header
            writer.writeheader()
            
            # Write all rows
            for row in self.data:
                writer.writerow(row)
        
        print(f"Metrics saved to {self.save_path} with {len(self.data)} rows and {len(sorted_keys)} columns.")
    
    def get_summary(self):
        """
        Get a summary of the current metrics data.
        
        Returns:
            dict: Summary information about the tracked metrics
        """
        return {
            'total_rows': len(self.data),
            'total_columns': len(self.all_keys),
            'column_names': sorted(self.all_keys),
            'config': self.config
            }