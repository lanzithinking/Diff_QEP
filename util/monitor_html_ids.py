import pandas as pd
import re
import os
import time
import glob
from tabulate import tabulate
import datetime
import sys
import hashlib

def extract_ids_from_html_files(directory='.'):
    """Scan all HTML files in the directory and extract IDs."""
    data = []
    html_files = glob.glob(f"{directory}/*.html")
    
    for html_file in html_files:
        with open(html_file, 'r', encoding='utf-8') as f:
            content = f.read()
            # Find all document.getElementById patterns
            matches = re.findall(r'getElementById\([\'"]([^\'"]*)[\'"]', content)
            for match in matches:
                if match.startswith('B-'):
                    parts = match.split('-')
                    if len(parts) >= 4:
                        # Extract just the significant digits before the "00"
                        value = parts[3]
                        if value.endswith('00'):
                            value = value[:-2]  # Remove the last two zeros
                        
                        data.append({
                            'file': os.path.basename(html_file),
                            'id': match,
                            'qEP': parts[1],
                            'seed': parts[2],
                            'value': value
                        })
    return data

def generate_table(data):
    """Generate a pivot table from the extracted data."""
    if not data:
        return pd.DataFrame()
        
    df_list = pd.DataFrame(data)
    # Create pivot table with qEP as rows and seed as columns
    pivot_table = df_list.pivot(index='qEP', columns='seed', values='value')

    # Set the name of the index to 'qEP\seed'
    pivot_table.index.name = 'qEP\\seed'

    return pivot_table, df_list

def detect_changes(old_data, new_data):
    """Detect which specific IDs have changed, with consistent ID format B-x-y-z."""
    if old_data is None:
        return ["Initial table created"]
    
    # Create dictionaries for easy lookup, using the base part as key
    old_dict = {}
    new_dict = {}
    
    for item in old_data:
        parts = item['id'].split('-')
        # Assert that we always have exactly 4 parts (B-x-y-z)
        assert len(parts) == 4, f"Invalid ID format: {item['id']}"
        
        base_id = f"{parts[0]}-{parts[1]}-{parts[2]}"  # B-x-y
        value = item['value']
        old_dict[base_id] = value
    
    for item in new_data:
        parts = item['id'].split('-')
        # Assert that we always have exactly 4 parts (B-x-y-z)
        assert len(parts) == 4, f"Invalid ID format: {item['id']}"
        
        base_id = f"{parts[0]}-{parts[1]}-{parts[2]}"  # B-x-y
        value = item['value']
        new_dict[base_id] = value
    
    # Find actual changes
    changes = []
    for base_id in set(new_dict.keys()):
        old_value = old_dict.get(base_id)
        new_value = new_dict.get(base_id)
        
        # Only report when values differ
        if old_value != new_value:
            # For new entries
            if old_value is None:
                changes.append(f"{base_id}-{new_value} → {new_value}")
            # For changed entries
            else:
                changes.append(f"{base_id}-{old_value} → {new_value}")
    
    return changes

def get_files_hash(directory='.'):
    """Generate a hash based on the content of all HTML files."""
    html_files = sorted(glob.glob(f"{directory}/*.html"))
    hash_obj = hashlib.md5()
    
    for file_path in html_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                # Hash the actual file content
                hash_obj.update(content.encode())
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
    return hash_obj.hexdigest()

def monitor_changes(directory='.'):
    """Monitor HTML files and update the table only when changes are detected."""
    last_hash = None
    last_data = None
    
    print(f"Monitoring HTML files for ID changes... (Ctrl+C to stop)")
    print("Table will update automatically when changes are detected.")
    
    try:
        while True:
            # Get hash of all HTML files
            current_hash = get_files_hash(directory)
            
            # Check if files have changed
            if current_hash != last_hash:
                # Clear screen and show update
                os.system('cls' if os.name == 'nt' else 'clear')
                print(f"Last updated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                
                # Extract IDs and generate table
                data = extract_ids_from_html_files(directory)
                
                if data:
                    # Detect which specific IDs changed
                    changes = detect_changes(last_data, data)
                    
                    # Generate and display table
                    pivot_table, _ = generate_table(data)
                    print("\nTable of values (qEP × seed):")
                    print(tabulate(pivot_table, headers='keys', tablefmt='grid'))
                    
                    # Display the changes
                    if changes:
                        print("\nUpdate:")
                        for change in changes:
                            print(f"  • {change}")
                    
                    # Save to CSV
                    pivot_table.to_csv('results_table.csv')
                else:
                    print("\nNo matching IDs found in HTML files.")
                
                print("\nMonitoring for changes... (Press Ctrl+C to stop)")
                last_hash = current_hash
                last_data = data
            
            # Small sleep to prevent CPU overuse
            time.sleep(1)
    
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
        sys.exit(0)

if __name__ == "__main__":
    # Set the directory to monitor (default is current directory)
    directory = '.'
    
    # Start monitoring
    monitor_changes(directory)
